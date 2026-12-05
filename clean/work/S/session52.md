# Session 52, line S: one prime first, then the pair

Date: 2026-11-28. Owner's direction: prove the machine's mechanisms for one prime first, part by part, then lift
each part to the pair. No unstick round. Script: `work/S/session52.py`. Kernel: `C:/dev/primes/proofs/OnePrimeWalk.lean`.

Owner's check of session 51: every number reproduced, 0 differences (the exceptions of RS and CH with their
counts, 32 of 104, 2 of 6, 10 of 52; the exception counts at q = 7, 13, 19; the second-moment table, 1,002 failing
primes, last 7,963, 7,867 passing; C_q = 1.417329 at 10^7 and 5,244,203 for the proved bound).

## A. One tooth (record)

The one-tooth machine: the rows are the primes up to q; row p strikes column n iff p | n; the period is q#.

### A1. Kernel `OnePrimeWalk.lean`

IsOpen q n := no prime p <= q divides n.
- `home_open`: column 1 is open on every machine (a row striking it would divide 1).
- `mirror_open`: column q# - 1, the image of column 1 under the flip on the period, is open (a row p <= q divides
  q#, so it would divide q# - (q# - 1) = 1). Stated for every q.
- `first_open_prime`: if m > 1 is open and no column strictly between 1 and m is open, then m is prime and m > q
  (the least prime factor r of m is open and r <= m, so r = m). No window is used.
- `walk_lands`: for q >= 3 the first open column after 1 exists, is at most q# - 1, is prime, is above q, and is
  the least prime above q.
Re-created in this session as `C:/dev/primes/proofs/OnePrimeWalk.lean` (import `Mathlib.NumberTheory.Primorial`;
not registered in the lakefile). Compiled alone from inside the kernel directory, `lake env lean --threads=1`,
first compile, no error and no warning. Axioms (compile of a copy with `#print axioms` appended): `home_open`
[propext]; `mirror_open`, `first_open_prime`, `walk_lands` [propext, Classical.choice, Quot.sound].
Owner's check: 430 machines q <= 3000, 0 differences. Prior art: Euclid and the sieve of Eratosthenes; card
research__proof__loop_algorithms entry 86. `walk_lands` is the one-tooth form of the RANGE statement.

### A2. The parts side by side (owner)

Home open, fields (period, mirror, count), the flip carrying openings, the walk landing on an open column: proved
in one tooth and in two. The landing certified: in one tooth by `first_open_prime` with no window; in two teeth
only below q'^2. The landing inside the window: automatic in one tooth (m < m^2); in two teeth this is W.
Why `first_open_prime` has no pair form: in one tooth every later row is itself an earlier open column; the pair
machine's rows come from the one-tooth walk and include primes on columns with one open member. Exhibit (owner's
run): the pair machine fed only by its own landings first lands on a pair that is not a twin at
(851, 853) = (23 x 37, 853); 93 of 434 landings to 20,000 are not twin pairs. In walk words: W is
t(q) + 2 < q'^2, t(q) the pair walk's landing, q' the one-tooth walk's.

### A3. The one-prime test of the mechanisms (owner's reading, checked)

| mechanism | one-prime form | status of the one-prime form |
|---|---|---|
| Walk from home, RANGE | the first open column after 1 is the least prime above q, below q# | PROVED with the machine's parts (`walk_lands`) |
| W | a prime in (q, q^2] | in print (Bertrand); kernel `AlignmentLimit.window_has_prime` |
| S2, V | a prime in every [h^2, h'^2) | not proved in print |
| Primorial flip | a prime within 3 P_s of (6 P_s)^2 | not proved in print |
| Lander chain | g and g^2 + 10 prime, chained | not proved in print |
| Run against the window | every q^2 - q columns hold an open column | in print with an unstated constant (Iwaniec 1978); explicit for 50 to 10,000 rows (Costello and Watts 2015) |

Check of the reading against the tree: S2 is "every twin stretch [h^2, h'^2) holds a twin column" and V = S2
(session 37); the flip (R.9.4) is "the home period around (6 P_s)^2 holds a twin column", a period of P_s
columns, 3 P_s numbers on each side; the lander chain (R.9.1) is g, g^2 + 10, g^2 + 12 prime with
g_(i+1) < g_i^2; the run against the window is FW. The reading stands. Three additions, one line each.
- S2, V and the flip in one prime ask for a prime in an interval of length about 4 sqrt(x) and sqrt(x) at x; the
  shortest interval in print is x^0.525 (Baker, Harman and Pintz 2001), which is longer.
- The run against the window: the Costello and Watts bound is h(k) <= 0.2775 k^2 ln k for the first k primes,
  50 <= k <= 10,000 (rows up to 104,729); with q = p_k >= k ln k it is below q^2 - q there. Below 50 rows the
  exact values are in print (Hagedorn 2009). Iwaniec's bound is C (k ln k)^2, the order of q^2, C unstated.
- So in one prime two mechanisms are proved (the walk; the window by Bertrand), one is proved on a finite range
  of rows and to an unstated constant beyond (the run), and three are open in print.

## B. Owner's runs after session 51 (recorded as the owner's)

B1. The lap length is free. G_l(q): N(a + l) <= rho_l N(a) for every a, rho_l = exp(-ln P / floor(W / l)), gives
    FW(q) as G(q) does. First lap, beta(l) = Var X_l / (l d)^2 with the exact variance:
    floor(W / l) ln(1 / beta(l)) >= ln P for some l at every prime 79 <= q <= 60,000; it fails for every l at 15
    primes: 7 to 31, 37, 41, 43, 47, 53, 61, 73. Best l: 18 at q = 97 (l d = 2.07, beta 0.317, 1.2 times the
    need), 40 at 997 (4.2 times), 70 at 4,999 (12.8), 80 at 9,973 (21.1). With the proved bound
    Var X_l <= l (C_q - d^2): last failing prime 50,873 (5,244,203 at l = q). At the primes 23 to 79 the exact
    n(l) = N(l)/P by inclusion and exclusion over the subsets of [0, l), l <= 20 (gate: n(2) = 0.591091,
    n(7) = 0.115838 at q = 23): floor(W/l) ln(1/n(l)) / ln P = 1.57, 1.91, 1.70, 2.00, 1.99, 1.88, 1.92, 2.07,
    2.26, 2.13, 2.26, 2.31, 2.19, 2.34 at q = 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79. So the
    first lap is open at no prime: full period to 29; exact count 23 to 79; exact variance 79 to 60,000; proved
    bound 50,877 to 10^7 (finite computations); session 51's proof above 10^7.
B2. One tooth (rows 2, 3, 5..q; d = prod (1 - 1/p); gate: longest gaps 6, 10, 14, 22, 26, 34, 40, 46 at
    q = 5..29). Hazard h(L) >= d at every L, 0 exceptions; least h/d at L = 2: 1.339, 1.266, 1.230, 1.204, 1.187,
    1.173, 1.162, 1.155. B: n(a + b) <= n(a) n(b) at every a, b >= 1, 0 exceptions at q = 5..29 (closest at
    (1, 2): 1.141 down to 1.030); no exception at the small machines, unlike rows 5, 7 in two teeth. Lap share
    n(a + q)/n(a) largest at a = 0: 0.0667 down to 0.00005, against 0.41 to 0.46 needed. The row tests of
    session 51 in one tooth: RS is FALSE AS STATED (rows 2..7, L = 8, row 5: 1 of 4 against 0.8; rows 2..19,
    L = 20, row 5: 3,850 of 11,444, 1.68 times its share); every exception at a row p <= L. CH is FALSE AS STATED
    in both orders (increasing: rows 2..13, L = 16, row 7, 2 of 12; rows 2..19, L = 18, row 3, 4,090 of 11,156,
    factor 0.950; decreasing: rows 2..7, L = 8, row 5, 1 of 4; rows 2..19, L = 20, row 5, 2,596 of 8,771, factor
    0.88). The stop of step 3 is the same in one tooth.
B3. Owner's candidates, FALSE AS STATED. SD: "the count of openings in the L columns after an opening is at most
    the count in L columns from any column, at every level k". Rows 5, 7, L = 5, k = 2: the share seen from an
    opening is 0.086 below. H: "the same for the partial sums over k". Rows 5, 7, L = 7, k = 2; one tooth rows
    2..13, L = 84, k = 12. Only the two ends hold: k = 0 (the lemma) and the mean, B4.
B4. The mean law M1: sum over j = 1..L of (R_j - 1) <= 0 at every L: after an opening the next L columns hold
    on average at most L d openings. Two teeth: every prime q <= 60,000 and every L <= q, none above zero
    (closest: rows 5, 7, L = 7, zero to four places). One tooth: q <= 3,000, largest -0.287. It gives
    Var X_L <= L d (1 - d) at every L.
B5. The generating-function law GF(R): E z^(X_L) <= (1 - d + d z)^L for every L and every z >= 0, X_L the number
    of openings among L consecutive columns. At z = 0 it is N(L) <= P (1 - d)^L; its second order at z = 1 is
    Var X_L <= L d (1 - d). Owner's runs: one tooth rows 2..5 to 2..19 and two teeth rows 5..7 to 5..23, every L
    from 1 to 6q + 40, 40 values of z in [0, 1): 0 exceptions; 40 values of z in (1, 4] at rows 2..7, 2..13,
    2..17 and 5..7, 5..13, 5..19: 0 exceptions. It holds at the rows 5, 7, where B fails.
    Closure (owner's argument). Let R = T u U and let no row of U have a phase that strikes two columns of the
    window. Fix the phases of T; S = the columns of the window that T leaves open. For 0 <= z <= 1:
    z^X = prod over x in S of (z + (1 - z)[x struck by U]) = sum over V inside S of
    z^|S - V| (1 - z)^|V| [V all struck by U], and by D the mean of the bracket is at most (1 - d_U)^|V|, so
    E_U z^X <= (1 - d_U (1 - z))^|S|. For z >= 1: z^X = prod (1 + (z - 1)[x open to U]) = sum over V of
    (z - 1)^|V| [V all open to U], and P(V all open to U) = prod over p in U of (1 - t |V| / p) <= d_U^|V|
    (t teeth; the strike phases of the columns of V are distinct). Either way E_R z^(X_L) <= E_T w^(X_L),
    w = 1 - d_U (1 - z), and GF(T) at w gives GF(R) at z. With no row X_L = L and both sides are z^L. So GF
    passes through every row with no phase on two columns of the window. The lemma alone does not: it needs
    GF(T) at w = 1 - d_U.

## 1. Pre-registration (written before any run of this session)

### Checks of B1 to B5

Routines of this session; the owner's are not on record here.
- B1. Var X_l exact from the pair law for every l <= 1,500 at every prime q <= 60,000 (the routine of session 51,
  gated there). Prediction: 0 differences: the 15 failing primes, no other; the four best l with their ratios.
  The proved bound: the largest of floor(W/l) ln(l d^2 / (C_q - d^2)) over l, every prime to 10^7; prediction:
  last failing prime 50,873. The exact n(l), l <= 20, q = 23..79, by inclusion and exclusion over 2^20 subsets;
  gates from the full period of session 51: n(2) = 21,978,040 / 37,182,145 = 0.591091,
  n(7) = 4,307,098 / 37,182,145 = 0.115838, and every n(l), l <= 20, at q = 23 against the period.
  Prediction: the fourteen ratios, 0 differences.
- B2. Gap histograms of the one-tooth machines 2..q, q = 5..29, by sieve (6,469,693,230 columns at 29). Gate:
  longest gaps 6, 10, 14, 22, 26, 34, 40, 46. Hand value before the run, rows 2, 3, 5: gaps 6, 4, 2, 4, 2, 4, 6, 2;
  N(2) = 14, five gaps above 2, h(2)/d = (5/14)/(8/30) = 1.339; N(5) = 2, lap share 2/30 = 0.0667. The row
  tests with the routine of session 51 turned to one tooth (a row shares a phase with the run exactly when
  p <= L). Prediction: 0 differences in the eight least hazards, the B table, the lap shares, and the six
  instances of RS and CH with their counts.
- B3. From the definition: Y = the count of openings in (o, o + L] over the openings o; X = the count in L
  columns from every column. Hand value before the run, rows 5, 7, L = 5: Y takes 1, 2, 3 at 4, 5, 6 of the 15
  openings; X takes 1, 2, 3 at 6, 18, 11 of the 35 columns; P(Y <= 2) = 0.600 against P(X <= 2) = 0.686, 0.086
  below. So SD reads P(Y <= k) >= P(X <= k). Prediction: the three instances fail as stated by the owner.
- B4. Two teeth, S(L) = sum over j <= L of (R_j - 1): every prime q <= 60,000, every L <= q (the owner's range).
  Extension to "every L" of the statement: every L of the period at q = 5..23 (exact fractions at q <= 13);
  every L <= 20,000 at every prime q <= 60,001. Hand value before the run, rows 5, 7: R_1..R_7 = 7/15, 56/45,
  14/15, 7/15, 28/15, 7/15, 14/9, sum 315/45 = 7: S(7) = 0 exactly. Prediction: none above zero anywhere; equality
  only at rows 5, 7, L = 7 (mod 35 it returns at L = 35) and at the multiples of the period. One tooth: the
  largest S(L) over 1 <= L <= q, q <= 3,000, is -0.287; S(L) against the closed form of C1 at q <= 13, exact.
  Refuted by: an L with S(L) > 0 (then M1 holds on a range of L only and C1 is stated on that range).
- B5. The distribution of X_L over the period, L = 1..178, one tooth rows 2..2 to 2..19, two teeth rows 5..5 to
  5..23. GF on z = k/40, k = 0..39, and z = 1 + 3k/40, k = 1..40, every machine. Prediction: 0 exceptions.
  The exact form: (1 - d + d z)^L - E z^X = (1 - z)^2 Q_L(z), and the coefficient of z^k in Q_L is the sum over
  i <= k of [P(Bin(L, d) <= i) - P(X_L <= i)]. If every coefficient is at least 0, GF holds at that L for every
  z >= 0 (this is X_L below the binomial in the convex order, more than GF). Run in integers: two teeth, the
  machines 5..q', q' <= 23, L <= 10; one tooth, the machines 2..q', q' <= 19, L <= 46. Prediction: every
  coefficient at least 0 in every case. Refuted by a negative coefficient (then GF at that L is certified by a
  count of real roots instead, and the convex order is FALSE AS STATED there).

### The test on C3: the row with a shared phase

Objects. Top row r on the machine M of the rows below it, t teeth, window of L columns, X the count of openings
of M in the window. w = z + t (1 - z) / r.
D3(r, L, z) = E_(M+r) z^X - E_M w^X, the difference between the row r as it is and r striking every opening of M
independently at its share. Room(r, L, z) = (1 - d (1 - z))^L - E_M w^X with d the share of M + r: the room
GF leaves on the machine below. GF(M + r) at (L, z) is D3 <= Room.
The identity of C3 (derived before the run): D3 = E_M SH - E_M IS, with
IS = w^X - z^X - (t X (1 - z) / r) z^(X - 1) >= 0 (the surplus of independent strikes over at most one strike),
SH = (1/r)(1 - z)^2 sum over the phases c of r, over the pairs of openings of the window that c strikes, of
z^(X - 2 - b), b the openings struck by c between the two. SH = 0 when no phase of r strikes two openings of
the window: one tooth (row 2 in M) L <= 2r; two teeth L <= min(a_r, r - a_r).
Machines: one tooth r = 5, 7, 11, 13, 17, 19 on M = 2..r-; two teeth r = 7, 11, 13, 17, 19 on M = 5..r-. Every
L = 1..6r + 40; z = 0, 0.25, 0.5, 0.75.
Gates. (g1) D3 from the two distributions equals -E_M IS at every L with SH = 0. (g2) One tooth, z = 0:
D3 = -E_M (r^-X ; X >= 2) at every L, because no gap of M reaches 2r on these machines (2r = 10, 14, 22, 26, 34,
38 against the longest gaps 4, 6, 10, 14, 22, 26 of M), so no window has all its openings, two or more, in one
class of r. (g3) D3 <= Room at every cell (GF, the owner's run).
Predictions.
- P3, one tooth: D3 <= 0 at every cell: the shared term stays under the independent surplus.
- P4, two teeth: D3 > 0 occurs, in between 1 and 40 per cent of the cells beyond the range SH = 0, at z = 0
  among them; where it is positive D3 / Room is at most 0.6.
- P5, the pair level. IS_2 = (t (1 - z) / r)^2 C(X, 2) z^(X - 2) is the first term of IS. In the first shared
  range of one tooth (2r < L <= 4r, where SH = (1/r)(1 - z)^2 sum over the pairs of openings 2r apart of
  z^(X - 2)): E SH <= E IS_2 at every cell, the ratio at most 0.6. Two teeth, min(a_r, r - a_r) < L <= r: the
  ratio E SH / E IS_2 passes 1 at some cell.
Refuted by: a positive D3 in one tooth (P3); no positive D3 in two teeth, or a ratio D3 / Room above 0.6 (P4);
a ratio above 1 in one tooth, or none above 1 in two teeth (P5).
Child: if P5 holds in one tooth, the statement of C4 is "the pairs of openings 2r apart, weighted by z to the
count of the other openings of the window, are at most 1/r of all pairs weighted the same", and its proof is
the next node; in two teeth the term to bound is the pairs a_r or r - a_r apart.
Test case for any argument: rows 5, 7, where GF holds and B fails at (2, 2).

## 2. Results of the checks

A2, the exhibit (a quick run, landings counted from the pair (5, 7), upper member at most 20,000): first landing
that is not a twin pair (851, 853); 92 of 433 landings are not twin pairs. The owner's 93 of 434 counts one more
landing and one more that is not a twin; the convention of the owner's count at the start is not on record here.

B1. Three differences in the text, none in the mathematics.
- Exact variance, every l <= 1,500, every prime 5 <= q <= 59,999: no l reaches the need at exactly the 15 primes
  7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 61, 73. Best l: 18 at 97 (l d = 2.07, beta 0.317, 1.2 times);
  40 at 997 (4.2); 70 at 4,999 (12.8); 80 at 9,973 (21.1); 120 at 59,999 (85.2).
- Proved bound: the last failing prime is 50,873. The next prime is 50,891: the owner's "50,877" is 3 x 16,959.
  Every prime from 50,891 to 9,999,991 passes.
- Exact n(l), l <= 20: gates n(2) = 0.591091, n(7) = 0.115838 at q = 23, and n(0..20) against the full period
  to 1.4e-15. The ratios: 1.57, 1.91, 1.69, 2.00, 1.99, 1.88, 1.92, 2.07, 2.26, 2.13, 2.26, 2.31, 2.19, 2.34 (best
  l = 20, 19, 19, 20, 18, 20, 20, 19, 19, 19, 20, 20, 19, 20). At q = 31 the value is 1.6949 (owner: 1.70).
- G_l gives FW as G does: N(k l) <= rho_l^k P = 1 at k = floor(W / l), and N is even (session 51).

B2. 0 differences. Longest gaps 6, 10, 14, 22, 26, 34, 40, 46; hazard exceptions 0; least h/d at L = 2: 1.339,
1.266, 1.230, 1.204, 1.187, 1.173, 1.162, 1.155; B: 6, 20, 42, 110, 156, 272, 380, 506 unordered pairs, 0
exceptions, closest at (1, 2): 1.141, 1.086, 1.064, 1.051, 1.043, 1.037, 1.033, 1.030; lap share largest at a = 0:
0.0667, 0.0381, 0.0061, 0.0051, 0.0020, 0.0017, 0.0005, 0.00005 against 0.43, 0.41, 0.46, 0.42, 0.44, 0.41, 0.42,
0.45. Row tests, rows 2..5 to 2..19: RS exceptions 0, 1, 4, 10, 13, 20, every one at a row p <= L; the owner's
cells: rows 2..7, L = 8, row 5: 1 of 4; rows 2..19, L = 20, row 5: 3,850 of 11,444 (1.682). CH increasing:
rows 2..13, L = 16, row 7: 2 of 12; rows 2..19, L = 18, row 3: 4,090 of 11,156 (0.950). CH decreasing: rows 2..7,
L = 8, row 5: 1 of 4; rows 2..19, L = 20, row 5: 2,596 of 8,771 (0.880). No exception at a row above L (the
proved part).

B3. 0 differences. Rows 5, 7, L = 5: P(Y <= 2) - P(X <= 2) = -0.0857. Rows 5, 7, L = 7: partial sums at k = 2:
-0.0095 (least -0.0286 at k = 3). One tooth rows 2..13, L = 84: partial sum at k = 12: -0.00005. At k = 0 and at
the last partial sum (the mean) the sign is the stated one in all three.

B4. Two differences.
- Two teeth, the owner's range (every prime q <= 59,999, every L <= q): none above zero. S(L) = 0 exactly at
  rows 5, L = 5 (the period) and at rows 5, 7, L = 7 (hand value 315/45 = 7; the owner's "zero to four places"
  is an exact zero). From q = 11 on the largest is -0.0711 (q = 11, L = 7).
- Beyond the owner's range the statement "at every L" is FALSE AS STATED: rows 5, 7, 11, L = 77:
  S(77) = 77/3645 = 0.0211 > 0 (exact fractions; the only L of the period 385 above zero). Elsewhere: every L
  of the period at q = 5, 7, 13 (exact) and 17, 19, 23: none above zero (largest -0.0222, -0.0503, -0.0658,
  -0.0632, -0.0780 at q = 7, 13, 17, 19, 23, away from the exact zeros); every L <= 20,000 at every prime q <= 59,999: above
  zero only at q = 11 (the 52 lengths L = 77 mod 385), largest elsewhere -0.0222 (rows 5, 7, L = 5 mod 35).
  The prediction of section 1 ("none above zero anywhere") is FALSE AS STATED.
- One tooth: with 1 <= L <= q the largest S(L) over the primes 5..2,999 is -0.531 (rows 2..7, L = 6). The
  owner's -0.287 is the value at rows 2..7, L = 30 (-0.2865); the range of L of the owner's run is not on
  record here (on L <= 6q + 40 the largest is -0.281, rows 2, 3, 5, L = 12). The sign is proved at every L (C1).

B5. 0 differences. GF on both grids, L = 1..178: 0 exceptions on the eight one-tooth machines 2..2 to 2..19 and
the seven two-teeth machines 5..5 to 5..23 (equality at L = 1). The integer certificate: every coefficient of
Q_L at least 0 at every L <= 178 on all fifteen machines (the registered ranges L <= 46 and L <= 10, and, read
after, every L to 178). So on these machines X_L is below the binomial in the convex order at every L <= 178,
and GF holds there at every z >= 0, not only on the grids.

## 3. The build

### C0. FW from the lemma at z = 0. PROVED for every q

Statement: for every prime q >= 5, P (1 - d)^W(q) < 1. So N(L) <= P (1 - d)^L at L = W(q) gives FW(q) at every q.
Proof. The rate W (-ln(1 - d)) / ln P is 1.708, 1.102, 1.306, 1.074, 1.203, 1.064, 1.160, 1.441 at q = 5..29 (the
owner's table) and at least 1.064 at every prime 5 <= q <= 97 (least at q = 19). For q >= 101:
-ln(1 - d) >= d > 2.4972 (1 - 1/ln^2 q)^2 / ln^2 q, W >= (q^2 - q - 2)/6 and ln P < 1.01624 q, so the rate is at
least (q - 1 - 2/q)(1 - 1/ln^2 q)^2 * 2.4972 / (6 * 1.01624 ln^2 q), which is 1.746 at q = 101 and increases
(the derivative of (q - 1)/ln^2 q is positive from ln q > 2). Checked numerically at every prime to 10^6: the
rate is at least 2.195 from q = 100 on and the proved bound at least 1.746. QED.
Prior art: the two estimates of session 51 (Rosser and Schoenfeld 1962).
One tooth: the rate (q^2 - q)(-ln(1 - d)) / ln q# is 1.82 at q = 5 and at least that at every prime to 10^6
(MEASURED).

### C1. The mean law M1

One tooth: PROVED for every q and every L, with a closed form.
P(0 and j both open) = prod over the rows of ((1 - 2/p) + (1/p)[p | j]): a row misses both columns at p - 2
phases, and at one more when it puts them in the same class. Multiplying out over the rows,
P(0 and j open) = sum over g | gcd(j, q#) of c_g / g, c_g = prod over the rows not in g of (1 - 2/p) >= 0. So
sum over j = 1..L of P(0 and j open) = sum over g of (c_g / g) floor(L / g) <= L sum over g of c_g / g^2 = L d^2:
the multiples of g up to L number at most L / g, because the first one is at g. The shortfall is exact:
S(L) = - sum over the even g | q# of (g / phi(g)^2) prod over the rows not in g of (1 - 1/(p - 1)^2) {L / g}
(the odd g drop out through the row 2). So S(L) <= 0 at every L, with equality exactly at the multiples of
the period. Checked in exact fractions at rows 2..5 to 2..13, every L <= min(P, 3000).
The same count with a row r outside the machine M (r not a row of M): sum over j <= L, r | j, of R_j =
sum over g of (c_g / (g d^2)) floor(L / (g r)) <= (1/r) sum over j <= L of R_j, since
floor(L / (g r)) <= floor(L / g) / r. PROVED for every M, r, L: of the pairs of openings of M within a range L,
those a multiple of r apart are at most 1/r. Summed over the ranges: Var X_L <= L d (1 - d) at every L, one tooth.
Prior art: the sums of the pair singular series through Ramanujan sums (Montgomery and Vaughan 1986;
Montgomery and Soundararajan 2004).

Two teeth: the same expansion, and where it stops.
P(0 and j open) = sum over g of (c_g / g) u_g(j), c_g = prod over the rows not in g of (1 - 4/p), u_g(j) = the
number of phase vectors of the rows of g that strike both columns. sum over j <= L of u_g(j) = W_g(L), the
number of pairs of teeth of the comb of g (the columns every row of g strikes at one phase vector) within L,
counted from each tooth over one period; the mean value is 4^omega(g) L / g, and
S(L) d^2 = sum over g > 1 of (c_g / g)(W_g(L) - 4^omega(g) L / g).
- One row, PROVED: W_p(L) <= 4L / p at every L. From a tooth the next teeth are at min(a_p, p - a_p),
  max(a_p, p - a_p), p, p, and then one period on; the k-th is at least k p / 4 (min >= (p - 1)/3 >= p/4,
  max >= (2p - 1)/3 >= p/2).
- Two or more rows: the term can be positive. Rows 5 and 7: the comb is {0, 5, 7, 12} mod 35 (the rows are at
  each other's tooth distance: 7 = 2 mod 5, 5 = a_7), and W_35(5) = 3 against 16 * 5 / 35 = 2.29.
- The sum: M1 "at every L" is FALSE AS STATED in two teeth (rows 5, 7, 11, L = 77, S = 77/3645). On the range
  L <= q it is MEASURED (every prime to 59,999, 0 above zero, two exact zeros). Reduction, PROVED: the rows above
  3L + 1 multiply every R_j, j <= L, by the same factor at most 1, so M1 at (q, L) for q > 3L + 1 follows from
  M1 at the machine of the rows up to 3L + 1; hence M1 on L <= q for every q is the pairs L <= q <= 3L + 1,
  and the run covers every L <= 19,999.
The lift of C1 does not close: this is the first rung of the build that stops, at the combs of two or more
rows. The build continues in one tooth.

### C2. The closure of GF. PROVED, both teeth

Setting as in session 51, section 4: independent rows, each at one phase; D for any phase laws.
Statement. R = T u U; no row of U has a phase that strikes two columns of S, where S is the set of the
columns of the window that T leaves open (for every phase vector of T). Then for every z >= 0,
E_R z^X <= E_T w^(X_T), w = 1 - d_U (1 - z); so GF(T) at (L, w) gives GF(R) at (L, z).
Proof. Fix the phases of T. For 0 <= z <= 1, z^X = prod over x in S of (z + (1 - z)[x struck by U]) =
sum over V inside S of z^|S - V| (1 - z)^|V| [V all struck by U]; the coefficients are at least 0; by D, applied
one column at a time (no row of U has a phase on two columns of V), the mean of the bracket is at most
(1 - d_U)^|V|; so E_U z^X <= (z + (1 - z)(1 - d_U))^|S| = w^|S|. For z >= 1,
z^X = prod (1 + (z - 1)[x open to U]) = sum over V of (z - 1)^|V| [V all open to U]; a row p of U misses all of
V at p - t|V| phases (the t|V| phases that strike a column of V are distinct), so the mean of the bracket is
prod over U of (1 - t|V|/p) <= prod (1 - t/p)^|V| = d_U^|V| (Bernoulli), and E_U z^X <= (1 + (z - 1) d_U)^|S| =
w^|S|. Take the mean over T: E_R z^X <= E_T w^(X_T). If GF(T) holds at w, this is at most
(1 - d_T (1 - w))^L = (1 - d (1 - z))^L. With no row X = L and both sides are z^L. QED.
Hypotheses: independent rows, one phase each, uniform on the phases for the count of the phases that miss V;
no phase of a row of U on two columns of S; 0 <= w (true for z >= 0).
Range. One tooth: a row p has no phase on two columns of the window when p >= L; with the row 2 in T the
openings of T are odd, their differences are even, and it is enough that p >= L/2. Two teeth: p > 3L - 2
(a difference delta <= L - 1 with p | delta or p | 3 delta -+ 1).
Consequences for every q (the finite machines by the integer certificate of B5).
- GF at a fixed L holds for every machine as soon as it holds for the machines of the rows below L/2 (one
  tooth) or up to 3L - 2 (two teeth), at every z >= 0.
- One tooth: GF holds at every L <= 46 for every q (the rows below 23 are the machines 2..2 to 2..19).
- Two teeth: GF holds at every L <= 10 for every q (the rows up to 28 are the machines 5..5 to 5..23). At z = 0:
  N(L) <= P (1 - d)^L for L <= 10 and every q.
- Rows 5, 7, two teeth: GF holds at every L and every z >= 0 (the certificate at L <= 35; one period further
  multiplies E z^X by z^15 and the bound by (1 - d + d z)^35 >= z^(35 d) = z^15). The same closes the machines
  of period at most 178: one tooth 2, 2..3, 2..5; two teeth 5 and 5, 7. B fails at 5, 7 at (2, 2); nothing in
  this argument gives B.

### C3. The row with a shared phase. PROVED (an exact identity), both teeth

M a machine, r a prime that is not a row of M, t teeth, X the count of openings of M in the window, m_c the
number of those openings that the phase c of r strikes (one tooth: the openings in the class c; two teeth: in
the classes c and c + a_r). The sum of m_c over the phases is t X. With w = z + t (1 - z)/r:
(1/r) sum over c of z^(X - m_c) = w^X - IS + SH,
IS = w^X - z^X - (t X (1 - z)/r) z^(X - 1) = sum over k >= 2 of C(X, k)(t (1 - z)/r)^k z^(X - k) for z <= 1,
SH = (1/r)(1 - z)^2 sum over the phases c with m_c >= 2 of sum over i = 0..m_c - 2 of (m_c - 1 - i) z^(X - 2 - i).
Proof: z^X (z^-m - 1) = m (1 - z) z^(X - 1) + (1 - z)^2 sum over i <= m - 2 of (m - 1 - i) z^(X - 2 - i).
IS >= 0 for every z >= 0 (the tangent of w^X at z lies below the curve); SH >= 0; SH = 0 exactly when no phase
strikes two openings of the window. The inner sum of SH is the sum over the pairs of openings struck by c of
z^(X - 2 - b), b the openings struck by c between the two. Taking the mean over M:
E_(M+r) z^X = E_M w^X - E_M IS + E_M SH, D3 = E_M SH - E_M IS.
So: D3 <= 0 on the windows where no phase of r strikes two openings (the closure, with the surplus E IS to
spare), and the whole of a positive D3 is carried by the windows where a phase strikes two or more.
The row statement this isolates, IND(M, r): E_(M+r) z^X <= E_M w^X for every L and z >= 0, that is
E SH <= E IS: the row as it is gives at most what independent strikes of each opening would. If IND holds for
every row on the machine of the rows below it, GF holds for every machine, with no room used:
E_R z^X <= E_(R - top) w^X <= ... <= (1 - d (1 - z))^L. Given the count X, independent classes for the
openings would make IND an equality; IND says the openings of M fall into the classes of r no more unevenly
than independent choices.

### C4. The first shared case in one tooth: where the build stops

M = 2..r-, the row r on top, 2r < L <= 4r. A class of r holds at most two openings of M (they are 2r apart), so
SH = (1/r)(1 - z)^2 N_2 z^(X - 2), N_2 = the number of pairs of openings of the window 2r apart.
Statement. For 0 <= z <= 1, GF(M + r) at (L, z) follows from GF(M) at (L, w) and
PAIR(z): E_M (N_2 z^(X - 2)) <= (1/r) E_M (C(X, 2) z^(X - 2)):
of the pairs of openings of a window, each weighted by z to the count of the other openings of that window,
those 2r apart are at most 1/r. (IS >= ((1 - z)/r)^2 C(X, 2) z^(X - 2), its first term.) Count by count:
E(N_2 | X = k) <= C(k, 2)/r for every k is enough.
- z = 1: PROVED for every M, r and L (C1: the pairs a multiple of r apart are at most 1/r). 2r is prime to the
  odd rows of M, so R_2r is the least of the R_j over the even j.
- z = 0: no window has exactly two openings 2r apart while 2r exceeds the longest gap of M (2r = 10..38 against
  4..26 on the machines to 19; by the published values the longest gap first passes 2r' at q = 67: 152
  against 142).
- 0 < z < 1: OPEN. The term: E_M (1[s and s + 2r open] z^(X - 2)), the count of the other openings of the
  window around a pair of openings 2r apart, against the same around any pair. The pair law gives the
  probability of the pair and not this count.
MEASURED (the test): E SH / E IS_2 at most 0.581 in the first shared range on the six machines.

### C5. The lift to two teeth

The identity of C3 holds as written with t = 2. A phase strikes two openings when they are a_r or r - a_r
apart (one phase) or a multiple of r apart (two phases). First shared case: from
L = min(a_r, r - a_r) + 1 on, which is (r + 2)/3 for r = 1 mod 3 and (r + 4)/3 for r = 2 mod 3 (the owner's
"(r + 2)/3" is the first of the two). Unlike one tooth, pairs of openings a_r apart with nothing between
occur from the start, so E SH is positive at z = 0.
IND in two teeth is FALSE AS STATED: the row 7 on the machine of the row 5, L = 10, z = 3/4:
D3 = 101677/2409451520 > 0 (D3 / Room = 0.0029). At the second order in 1 - z this is the row term of M1 for
the row 7 on the machine 5, summed over the ranges, which is positive at L = 10, 11.

## 4. Results of the test on C3

Machines and grid as registered: 6 top rows in one tooth, 5 in two teeth, every L <= 6r + 40,
z = 0, 0.25, 0.5, 0.75.
Gates. g1: where no phase strikes two openings (L <= 2r in one tooth; L <= 2, 4, 4, 6, 6 for r = 7..19 in two
teeth) D3 from the two distributions equals -E IS to 2.2e-16. g2: one tooth, z = 0: E SH = 0 at every L, to
1.1e-16. g3: D3 <= Room at every cell.

| teeth | top row | cells beyond SH = 0 | D3 > 0 | largest D3 / Room | E SH / E IS_2, first shared range: largest, cells above 1 |
|---|---|---|---|---|---|
| 1 | 5 | 240 | 0 | | 0.474 at (L, z) = (16, 0.25); 0 of 30 |
| 1 | 7 | 272 | 0 | | 0.581 at (20, 0.25); 0 of 42 |
| 1 | 11 | 336 | 0 | | 0.450 at (40, 0.25); 0 of 66 |
| 1 | 13 | 368 | 0 | | 0.451 at (50, 0.25); 0 of 78 |
| 1 | 17 | 432 | 0 | | 0.415 at (64, 0.25); 0 of 102 |
| 1 | 19 | 464 | 0 | | 0.415 at (68, 0.25); 0 of 115 |
| 2 | 7 | 320 | 1 | 0.0029 at (10, 0.75) | 1.167 at (4, 0); 1 of 17 |
| 2 | 11 | 408 | 0 | | 0.475 at (11, 0.75); 0 of 27 |
| 2 | 13 | 456 | 0 | | 0.264 at (13, 0.75); 0 of 36 |
| 2 | 17 | 544 | 0 | | 1.016 at (15, 0); 1 of 44 |
| 2 | 19 | 592 | 0 | | 0.669 at (14, 0); 0 of 52 |

Sizes, one tooth, top row 19 on 2..17: at L = 39 (the first shared length) E SH is 0, 1.2%, 2.3%, 3.1% of
E IS at z = 0, 0.25, 0.5, 0.75; at L = 76: 0, 23%, 32%, 34%; at L = 154: 0, 17%, 43%, 55%. The room of GF on
the machine below is larger than E IS throughout (L = 76: Room 6.4e-7, 2.9e-5, 9.1e-4, 1.0e-2 against E IS
1.2e-15, 6.7e-8, 2.7e-5, 5.6e-4).
Read after the registered run, same distributions, the grids of B5 (z = k/40 and z = 1 + 3k/40):
- one tooth, top rows 3, 5, 7, 11, 13, 17, 19: D3 <= 0 at every one of 58,400 cells;
- two teeth, top row 7 on the row 5: D3 > 0 at 15 of 3,280 cells with z < 1 (L = 10, 11) and at 246 of 3,280
  with z > 1 (L = 8..15), largest D3 / Room 0.119 at (L, z) = (11, 1.825); exact at (10, 3/4):
  101677/2409451520;
- two teeth, top rows 11, 13, 17, 19, 23: D3 <= 0 at every one of 55,840 cells.

Scorecard.
- Checks: B1, B2, B3, B5 as predicted. B4: "none above zero anywhere" FALSE AS STATED (rows 5, 7, 11, L = 77).
- Gates g1, g2, g3: held.
- P3 (one tooth, D3 <= 0 at every cell): held.
- P4 (two teeth, D3 > 0 at 1 to 40 per cent of the cells, z = 0 among them): FALSE AS STATED. One cell of 2,320
  (0.04 per cent), at z = 0.75; none at z = 0. Its second half (D3 / Room at most 0.6 where positive) held.
- P5: one tooth, E SH <= E IS_2 at every cell with ratio at most 0.6: held (0.581). Two teeth, the ratio
  passes 1 at some cell: held (two cells, rows 7 and 17, both at z = 0).

## 5. Where line S stands

PROVED for every q (this session).
- Kernel `OnePrimeWalk`: `home_open`, `mirror_open`, `first_open_prime`, `walk_lands` (the one-tooth RANGE).
- C0: P (1 - d)^W(q) < 1 for every q >= 5: the lemma at L = W gives FW at every q.
- C1, one tooth: M1 at every L with its closed form; the pairs of openings a multiple of an outside prime r
  apart are at most 1/r at every range; Var X_L <= L d (1 - d). Two teeth: one row's comb, W_p(L) <= 4L/p;
  the reduction of M1 at (q, L) to the rows up to 3L + 1.
- C2: the closure of GF, both sides of z = 1, both teeth; GF at every L <= 46 (one tooth) and every L <= 10
  (two teeth) for every q; GF for the rows 5, 7 at every L.
- C3: the identity E_(M+r) z^X = E_M w^X - E_M IS + E_M SH, both teeth; GF for every machine follows from IND
  at every top row.
- C4 at z = 1: PAIR(1) for every M, r, L.
MEASURED.
- IND, one tooth: top rows 3..19 on the rows below, L <= 6r + 40, 80 values of z in [0, 4]: 0 of 58,400 cells
  above zero. IND, two teeth: top rows 11..23: 0 of 55,840 cells.
- The convex order: X_L below Bin(L, d) at every L <= 178 on the fifteen machines (integers).
- M1, two teeth, on L <= q: every prime to 59,999.
- E SH / E IS_2 at most 0.581 in the first shared range of one tooth.
FALSE AS STATED.
- M1 in two teeth "at every L": rows 5, 7, 11, L = 77: S = 77/3645.
- IND in two teeth: the row 7 on the row 5, L = 10, z = 3/4: D3 = 101677/2409451520.
OPEN.
- The first rung that does not close: the lift of C1 (M1 in two teeth on L <= q), at the combs of two or more
  rows.
- One tooth: the build stops at C4. The exact term: E_M (1[s and s + 2r open] z^(X - 2)) for 0 < z < 1: the
  count of the other openings of the window around a pair of openings 2r apart. The statement that would
  close it: PAIR(z), or count by count E(N_2 | X = k) <= C(k, 2)/r; beyond the first shared range, IND.
- Two teeth: IND at the top rows from 11 on; with GF at the rows 5, 7 (proved) it gives GF for every machine.

## 6. Next test (not run): the classes given the count

Objects. One tooth, M = 2..r-, the row r on top (r = 5..19), a window of L columns with exactly k openings of
M; their distribution over the classes mod r. CL(r, L, k): the mean of (1/r) sum over the classes of v^(n_c),
given X = k, is at most (1 + (v - 1)/r)^k for every v >= 0: given the count, the openings fall into the classes
of r no more unevenly than k independent choices. In the first shared range it is
E(N_2 | X = k) <= C(k, 2)/r. CL at every k gives IND at every z.
Routine: for every window of the period of M the class counts n_c (the openings on each progression of step
r), binned by k; machines to 2..17 with r to 19; L = 2r + 1, 3r, 4r, 6r, 6r + 40.
Gates: summed over k with the weights z^k P(X = k), the two sides reproduce E_(M+r) z^X and E_M w^X of this
session at z = 0.25, 0.5, 0.75.
Prediction: CL holds at every (L, k) with at least 1,000 windows; r E(N_2 | X = k) / C(k, 2) at most 0.8
there; exceptions, if any, only at the least count k that a window of that length can hold.
Refuted by: an exception of CL at a cell with 1,000 windows or more that is not at the least count.
Child: if CL holds count by count, its first case k = 2 (given exactly two openings in the window, they are
2r apart with probability at most 1/r) is a statement about three consecutive gaps of M; then the same in two
teeth at the top rows from 11 on.
