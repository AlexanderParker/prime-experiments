# Session 59, line S: the written entries in the kernel; the twin covering at L from q to W

Part 1: the entries of the ledger of session 58 that were written only, one Lean file per group in
`C:/dev/primes/proofs`, each compiled alone with one thread. Part 2: the open node of section 6 of session 57.
Script `session59.py`.

## 0. Owner's check of session 58

0 differences. The nine files rebuilt one at a time from proofs/ with one thread, in import order
(LineSK1Machine 27 s, LineSK2ThmA 25, LineSK3LemmaK 36, LineSK4ThmFZ 27, LineSK5Step 25, LineSK6Band 22,
LineSK7Identities 38, LineSK7RowClosure 27, LineSK7EasyRow 29): 0 errors, warnings only. LineSAxioms: 147
theorems, 0 with sorryAx, 142 on propext, Classical.choice, Quot.sound, 5 on fewer. No sorry, admit, axiom,
native_decide or extern. Statements read: Nwin counts the starts of the full period with every column of the
window struck, toothRow and twinRow strike by divisibility, exceeds_of_Z_twin concludes about that count.

## 1. Pre-registration of Part 2 (written before any run)

Object (section 6 of session 57, as written). Machine 5..q (q = 19, 23, 29), two teeth: the row p at the
phase f strikes the column n iff p | 6(f + n) - 1 or p | 6(f + n) + 1. A phase strikes the two classes u and
u + h (mod p), h = 3^-1 mod p. The class of the rows up to y (y a row, y < q): the starts s = 0 modulo every
row up to y; on the window 1..L the rows up to y strike n iff p | 6n - 1 or p | 6n + 1; the fixed columns
c_1 < c_2 < .. are the rest. The free rows (y < p <= q) take every tuple of phases (the class is a full set of
their residues). L runs from q to W(q) = (q^2 - q)/6 (19..57, 23..84, 29..135), every cell with a start left.
- Exact covering: P(c_1 .. c_C all struck) = prod (1 - mu_i), mu_i = P(c_i missed | c_1 .. c_(i-1) struck), by
  enumeration of every phase tuple of the free rows.
- Independent covering: (1 - delta)^C, delta = prod over the free rows of (1 - 2/p).
- The gap D = sum ln((1 - mu_i)/(1 - delta)) = ln(exact) - ln(independent), split by a chain of conditional
  misses from delta to mu_i, one phase tuple at a time, with S the classes of the earlier fixed columns of
  a row and m_p the phases of p that strike a class of S:
  R, the raised shares: a row that struck no earlier column, with the class of c_i new, misses c_i at
  1 - 2/(p - m_p) in place of 1 - 2/p;
  U, the rows used up: a row that struck an earlier column, with the class of c_i new, misses c_i;
  SFc, the shared classes: a row with the class of c_i in S strikes c_i exactly when its phase does (it then
  struck the earlier column of that class: forced) and misses it otherwise;
  SFp, a phase striking two classes: the rest to the exact miss (the phases of an unstruck row on a class of S
  are excluded, so it strikes a new class at g/(p - m_p) with g = 0, 1 or 2; a used-up row whose phase has c_i
  as its other class strikes c_i).
  D = R + U + SFc + SFp. need = C ln(1 - delta) - L ln(1 - d) - cost; the class obeys the twin lemma at L iff
  D <= -need; slack = -need - D.
- Gate: the product of the (1 - mu_i) against the covering counted directly over the period (sieve of every
  start of the class) on 5..19 at every L of the range, and on 5..23 for y = 5, 7: 0 differences.

Predictions (section 6 of session 57, with numbers).
- Owner's (session 57): the exact covering is below the independent one at every cell (D < 0), and the
  shared-class part carries most of the gap, as in one tooth.
- Mine: D < 0 at every cell; SF = SFc + SFp carries more than half of |R| + |U| + |SF| summed over the cells
  on each machine; R > 0 at every cell; the need is negative at every cell and every class obeys the lemma
  (slack > 0) with least slack between 2 and 8 on each machine; SFp is negative at most cells (the excluded
  phases lower the raised shares).
Refuted by: a cell with D > 0 (exact covering above the independent one); a cell with slack < 0 (a class
above the twin lemma); SF carrying less than half.
Child: if D < 0 everywhere with SF carrying it, a proved bound of the shared-class part for the rows within 3L
(the first statement the lemma at L = W needs); if a cell has D > 0, the class and the history that raise the
covering, and which part.

## 2. Part 1: the kernel

Six new files in `C:/dev/primes/proofs`, each compiled alone from that directory with one thread
(`lake env lean --threads=1`), one lean process at a time; the files imported by later ones written as
oleans with `lean -o` (K8, K9; then K10 to K13 for the audit). Audit `LineSAxioms.lean` (regenerated, all
fifteen files, one `#print axioms` per theorem; output `session59_axioms.txt`): 247 theorems, 0 errors,
0 with sorryAx; 238 on propext, Classical.choice, Quot.sound; 6 on propext, Quot.sound; 3 on propext. Of the
100 new theorems: 96 on the three, 2 on propext, Quot.sound (`bandFree_of_smooth`, `not_smooth_and_stp`),
2 on propext (`os_2_3_5`, `os_2_7`). No sorry, admit, axiom, native_decide or extern in the files.

| file | lines | theorems | compile alone | contents |
|---|---|---|---|---|
| LineSK8Signs | 490 | 18 | 29 s | OS and DK through an easy row; OS gives SB and TS; TS gives GF; SB gives the exponential form; the independent row (TS kept) |
| LineSK9Pairs | 573 | 24 | 27 s | D1 (both teeth), PH0, the need identity, E, R1; the pair law; M1 with its exact sum, the multiples of r, PAIR(1) |
| LineSK10AnyRow | 310 | 11 | 33 s | the recursions of T (B3) and D (B4) through any row |
| LineSK11Gate | 730 | 40 | 38 s | the gate closed forms; Proposition R; the chain frame and its base; one period and independent strikes (generating forms); the two-term bound |
| LineSK12TwinCount | 74 | 5 | 25 s | the four-case count of a band in two teeth |
| LineSK13Check | 43 | 2 | 47 s | the integer check of OS by kernel evaluation, 2..5 to L = 30 and 2..7 to L = 58 |

### Item by item (statement, the hypotheses the kernel needed, where it stopped)

1. OS through an easy row. PROVED (kernel): `LineSK8Signs.OS_easy`. Statement: M a machine, r an easy row on
   the window V and the next column y0 (no phase on two of the columns, each struck at t of the n phases),
   T_k >= 0 on M at every k; then T'_k >= 0 on M ++ [r] at every k, with d' = d (1 - t/n). Hypotheses the
   kernel needed: d >= 0 and |V| <= L; d <= 1 is not used. The bounds θ <= 1 and θ X <= 1 come from the row
   itself (`easy_count`: on an easy row the open columns take t phases each, all different, so t X <= n);
   the written "t X <= r" is this. OS on M enters at k and k + 1 only. The statement carries y0 because it
   reuses the recursion of K7.
2. DK through an easy row. PROVED (kernel): `DK_easy`. Hypotheses the kernel needed: the next column is open
   on M at the share d (P(Y = 1) = d, written as an assumption on M), every row of M has a phase, d >= 0. The
   case (k + 2) θ > 1 uses θ (X + Y) <= 1 (the open columns among the L + 1 take disjoint phases): there
   D'_k = (1 - θ) d (1 - (k + 1) θ) P(X = k + 1) >= 0 by the share of Y; the written "D_(r-1) = d a_r,
   D_k = 0 from k = r on" is this case in one tooth.
3. TS gives GF. PROVED (kernel): `TS_gives_GF`. Statement: a law a on 0..L with total mass 1 and mean L d
   (U_0 = 0), 0 <= d < 1; if sum T_(k+1) z^k >= 0 at every z >= 0, then G(z) <= (1 - d + d z)^L at every
   z >= 0. Proof in the kernel by the mean value theorem on G(z)/(1 - d + d z)^L (`le_at_one`: a function with
   derivative (1 - z) g(z), g >= 0, is largest at 1 on z >= 0). Hypotheses: d < 1 (so 1 - d + d z > 0 at
   z = 0), the mean, the mass; the derivative of G is the kernel's G' (`hasDerivAt_Gf`).
4. SB gives the exponential form. PROVED (kernel): `SB_gives_exp`: G(z) <= exp(-L d (1 - z)) at every z >= 0.
   Hypotheses: the mean and the mass; no condition on d.
5. OS gives SB, OS gives TS. PROVED (kernel): `OS_gives_SB` (needs d >= 0 and a >= 0, no mean),
   `OS_gives_TS`. `Gf_zero`: G(0) = P(X = 0), the form used for FW.
6. The independent-row and one-period forms.
   - T, independent strikes. PROVED (kernel): `indep_T`: from G_b(z) = G_a(θ + (1 - θ) z) alone, the mean
     of b is L d (1 - θ) (derived, not assumed) and (1 - z) T_b(z) = (1 - θ)^2 (1 - z) T_a(θ + (1 - θ) z);
     `indep_TS`: TS is kept for 0 <= θ <= 1 (at z = 1 by continuity).
   - T, one period further. PROVED (kernel): `period_T`: from G_(L+P)(z) = z^A G_L(z), A = d P, A >= 1, the
     mean of the longer law is (L + P) d (derived) and (1 - z) T_(L+P)(z) = (1 - z)(z^A T_L(z)
     + A (1 - d) z^(A-1) G_L(z)); `period_TS`: TS at L gives TS at L + P (needs a >= 0, d <= 1).
   - D: `indep_NC` (the NC form at a tilt is carried to the tilt θ + (1 - θ) z), `indep_D`
     ((1 - z)^2 sum D'_k z^k = (1 - θ)^2 (1 - z)^2 sum D_k w^k; hypothesis: the share of the next column of
     the thinned law, sum b' = d (1 - θ) sum a'), `period_NC`. PROVED (kernel).
   - Stopped: the coefficient forms. OS kept under independent strikes and one period further (T_k at L + P
     equals T_(k-A) at L plus d (1 - d) P a_(k-A)), and D_k(L + P) = D_(k-A)(L), are not built: the exact goal
     left is the coefficient of z^j in z^A T_L(z) + A (1 - d) z^(A-1) G_L(z), and in (1 - θ)^2 T_a(θ + (1 - θ) z),
     read off as nonnegative from T_k >= 0, a_k >= 0 (the identities of the generating functions are kernel;
     the step from them to the coefficients is the identity theorem for polynomials, not written in Lean).
7. D1, E, R1, PH0, the need identity. PROVED (kernel), `LineSK9Pairs`.
   - D1: `noShare_tooth_adj` (rows p >= 2; primality not used), `noShare_twin_adj` (primes p >= 5: the
     differences of the two classes of adjacent columns are 4, 6, 8), `D1_tooth`, `D1_twin`:
     c({x, x + 1}) <= c({x}) c({x + 1}).
   - PH0: `PH0`, `PH0_phase`: c_rs(S) <= c_(r::rs)(S); the only hypothesis is that the row has a phase.
   - The need identity: `need_identity`, for any row, any S, any y (no hypothesis but n > 0).
   - E: `E_bound`: d_up E_low[c_up(S') 1(low misses y)] <= P(S struck, y open), hypotheses NoShare(up; S, {y})
     and every row of up has a phase. The run form (R_low = the rows p <= 3L + 1) is not in this file: it is
     `twin_one_each` of K3 on L + 1 columns, which asks p >= 3L + 4 (the written form uses p > 3L + 1, the
     differences delta <= L only).
   - R1: `R1`, the row first: Delta_R(S) = (1/n) sum over the phases off y of Delta'(S minus B_f)
     + d' ((t/n) c_R(S) - (1/n) sum over the phases on y of c'(S minus B_f)). Hypotheses: every lower row has a
     phase, y not in S; any t (the written form is t = 2).
8. M1 with its closed form, PAIR(1). PROVED (kernel), `LineSK9Pairs`.
   - The pair law of one tooth on the machine: `Ex_open2`, `share2_tooth`, `pair_tooth`:
     P(x and x + j open) = prod (p - 2 + [p | j]) / p, rows p > 0 (primality not used).
   - M1: `M1_exact`: sum over j <= L of prod_p ((1 - 2/p) + [p | j]/p) = sum over t inside S of
     (prod_t 1/p)(prod_(S - t) (1 - 2/p)) floor(L / prod t) (rows distinct primes); `M1_le`: at most
     L prod (1 - 1/p)^2.
   - `M1_multiples`: for a prime r outside the rows, the pairs a multiple of r apart are at most 1/r of all.
   - `ranges_sum`, `PAIR_one`: summed over the ranges, sum over the multiples j of r of (L - j) R_j <=
     (1/r) sum over j of (L - j) R_j: PAIR(1) as a statement about the pair sums. The machine identity
     E C(X, 2) = sum (L - j) P(0, j open) is written only, and so is the closed form of the shortfall with
     g / phi(g)^2 (not built this session).
9. B3 of session 53 and B4 of session 54 at any row. PROVED (kernel), `LineSK10AnyRow`.
   - `T_any_row`: T'_k = (easy right side) + (1/n)[d'(L - k) V_k - (d'(L - 2k) + k + 1) V_(k+1)
     + k (1 - d') V_(k+2)], V_j = E_M sum_c Pi_c(j), Pi_c(j) = sum over i < m_c - 1 of (m_c - 1 - i)[X - i = j].
     Hypothesis: only that every column of V is struck at t phases; no easiness, no next column.
   - `D_any_row`: D'_k = (easy right side) - (1/n) mu_(k+1) + (1/n)[VY_(k+2) - VY_(k+1) - d'(V_(k+2) -
     V_(k+1))], mu_(k+1) = E_M[Y sum over the t phases on y0 of m_c; X = k + 1]. Hypotheses: y0 not in V, every
     column of V and y0 struck at t phases. With t phases on y0 the term mu carries the sum over them (the
     written one-tooth form has the one phase c*).
   - Tools: `taylor` (f(x - m) = f(x) - m (f(x) - f(x - 1)) + sum (m - 1 - i) D2f(x - i), m <= x), `d2_gT`,
     `d2_le` (the second differences live on k, k + 1, k + 2), `sum_mc` (sum_c m_c = t X).
10. The gate closed forms. PROVED (kernel), `LineSK11Gate`: `gate_binomial` (a ln z - ln(1 - b + b z) <=
    K(a, b) for 0 < a, b < 1, z > 0), `gate_binomial_at` (equality at z* = a (1 - b)/(b (1 - a))), `gate_exp`,
    `gate_exp_at` (rho ln z + 1 - z <= I(rho), equality at z = rho), `K_ge_dI`, `log_mix_ge`,
    `exceed_GF_iff` and `exceed_EXP_iff` (B1 (i) of session 55, both directions; hypothesis: the cost
    theta >= 0), `Z_LEM_necessary` (B1 (iii): needs x in [0, 1) and V x >= rho L d, that is s >= 0). The
    lemmas take any d, so the gate with twin products (session 57) is the same theorems.
11. Proposition R. PROVED (kernel) with hypotheses, `LineSK11Gate`.
    - (a) `PropR_a`: with L (-ln(1 - d_y)) <= theta, no class exceeds GF(kappa), EXP(kappa), LEM(kappa)
      (kappa <= 1, d_q <= d_y, rho <= kappa); `K_le_neglog`, `Ie_le_one`.
    - (b) `rho_lower`: from Phi >= pi(L) - pi(y) and the bounds pi(L) >= (L/ln L)(1 + 1/(2 ln L)),
      pi(y) <= (y/ln y)(1 + 3/(2 ln y)), e^(-gamma)(1 -+ eps)/ln y around d_y (hypotheses), rho >= g(L);
      `PropR_b_LEM` (rho >= kappa_+ and x >= d: Z does not exceed LEM(kappa)), `PropR_b_GF_EXP` (rho >= kappa:
      no tilt z <= 1 exceeds). The +1 of Phi = 1 + pi(L) - pi(y) is not needed. Resting on computation: that
      the least of g on the range is at an end, and the comparison of g with kappa_+ at y from 293 to 10^30
      and every prime y < 293 by exact count.
12. The chain frame. PROVED (kernel), `LineSK11Gate`: `tilt_map` (z_r + (1 - z_r)/r = z_(r-)), `tilt_one`
    (1 - d_r + d_r z_r = 1 - d_q), `row_two_base` (on the row 2 alone, E z^X <= ((1 + z)/2)^L at every z >= 0,
    every L, every start; the counts of the two phases are computed in the kernel: `cnt2_add_two`,
    `cnt2_one`, `cnt2_even`, `cnt2_odd`), `chain_le`, `delta_chain` (Delta_r(L) = (d_q/d_r)^2 sum D_k z_r^k
    by (I3)), `delta_step`. The closed form Delta_2(L) = d_q^2 z_2^((L-1)/2) is written only.
13. The two-term bound. PROVED (kernel), `LineSK11Gate`: `bonferroni_point` ([k = 0] <= 1 - k + C(k, 2)),
    `bonferroni_count` (C <= L - sum floor(L/p) + sum floor(L/(p p'))), `two_term` (C <= L (1 - sum_(p <= L) 1/p
    + sum_(p p' <= L) 1/(p p')) + #B), `abel_blocks`, `abel_bound` (the partial summation with a step majorant:
    with g non-increasing, g_K >= 0 and upper bounds U_k of the partial sums,
    sum g_k s_k <= g_K U_K + sum U_k (g_k - g_(k+1))), `block_majorant`. Hypothesis: the band primes are
    distinct primes; the floors enter only through floor(L/p) >= L/p - 1 and floor(L/(p p')) <= L/(p p').
14. The twin four-case count. PROVED (kernel), `LineSK12TwinCount.four_case`:
    C = N(s, s) + N(s, t) + N(t, s) + N(t, t); `bandFree_iff` (band-free iff smooth or smooth times one prime
    above y2), `not_smooth_and_stp` (never both; needs y1 <= y2). Hypothesis: 6 L + 1 below the square of
    every prime above y2.
15. The integer check. `LineSK13Check`: OS at every L <= 30 on 2..5 and at every L <= 58 on 2..7, in
    integers (P^2 T_k = A sum_(j>=k) (L - j) c_j - (P - A) sum_(j>=k+1) j c_j >= 0), PROVED by `decide +kernel`
    (kernel evaluation): `os_2_3_5`, `os_2_7`, the file alone in 47 s. The size of the check on the machines
    to 2..23: the work is the period times the sum of the lengths times the rows; 2..7 to L = 58 is
    210 * 1,711 * 4 = 1.4 * 10^6 column tests in about 40 s; 2..23 is 223,092,870 * 1,711 * 9 = 3.4 * 10^12,
    2.4 * 10^6 times as much (about 10^8 s at this rate), and the evaluation holds the period as a list of
    2.2 * 10^8 terms. It does not run alone under 64 GB shared; stopped there. The same holds for GF at
    L <= 46 (machines to 2..19, period 9,699,690) and NC at L <= 57 (B_L up to 2..23).

Every item went through to the statement named, except the coefficient forms of item 6 and the run form of E
(item 7), whose exact goals are written there, and the integer checks above 2..7 (item 15, by size).

## 3. Part 2: the twin covering at L from q to W(q)

Gate: the chain product against the covering counted over every start of the class (sieve of the period):
5..19 at y = 5, 7, 11, 13 and 5..23 at y = 5, 7, 11, every L from 1 to W: 0 differences. The mean of the last
conditional miss equals the counted misses at every column (asserted), and the product of the (1 - mu_i)
equals the counted covering at every cell (asserted).

Every class of the rows up to y has no start left before W:

| machine | W | first length with no start left, y = 5 / 7 / 11 / larger | cells with a start left (q <= L) |
|---|---|---|---|
| 5..19 (d = 0.23424) | 57 | 25 / 19 / 19 / 19 | 6 |
| 5..23 (d = 0.21387) | 84 | 33 / 32 / 23 / 23 | 19 |
| 5..29 (d = 0.19912) | 135 | 43 / 40 / 30 / 29 | 26 |

At y = 5 on 5..29 one start of 215,656,441 is left at L = 42 and none at 43; at L = W no class of the rows up
to y has a start left on any of the three machines.

The covering against the independent one and the twin lemma (D = ln exact - ln independent; slack =
-need - D, need = C ln(1 - delta) - L ln(1 - d) - cost):

| machine | cells | D > 0 | D (least, largest) | least slack (y, L) | need (largest) | R | U | SF = SFc + SFp | share of |R| + |U| + |SF| carried by U / SF / R |
|---|---|---|---|---|---|---|---|---|---|
| 5..19 | 6 | 0 | -2.761, -1.697 | 3.680 (5, 19) | -1.944 | +5.10 | -35.63 | +16.37 | 0.624 / 0.287 / 0.089 |
| 5..23 | 19 | 0 | -7.448, -2.320 | 4.354 (5, 24) | -1.964 | +15.89 | -121.25 | +35.03 | 0.676 / 0.235 / 0.089 |
| 5..29 | 26 | 0 | -9.511, -2.079 | 5.308 (5, 29) | -1.985 | +26.57 | -180.87 | +14.29 | 0.676 / 0.225 / 0.099 |

(R, U, SF summed over the cells.) Findings:
- The exact covering of the fixed columns is below the independent covering (1 - delta)^C at every cell:
  51 cells, 0 exceptions. Every class obeys the twin lemma at every length from q to its first empty length
  (least slack 3.68, 4.35, 5.31: the least slack grows with q), and the need is negative at every cell: the
  independent covering already obeys the lemma there.
- The rows used up carry the gap: U is the largest negative part at every one of the 51 cells, and carries
  0.62 to 0.68 of the sizes. R is positive at every cell. The shared-class part taken whole (SF) is positive
  at 37 of the 51 cells: in two teeth it raises the covering.
- Split of SF: SFc (a row with the class of c_i among the earlier ones: forced strike or certain miss) is
  negative at 42 of the 48 cells where it is finite; SFp (a phase striking two classes) is positive at every
  one of the 48: a used-up row whose phase has c_i as its second class strikes c_i for certain, and this
  outweighs the phases an unstruck row loses to a class of S. At 3 cells (5..29, y = 7) the intermediate miss
  after SFc reaches 1 (every row at that column has its class among the earlier ones and missed it, or is
  used up), so SFc and SFp are infinite separately and finite together.
- Per column the conditional miss is not always above the independent one: mu_i < delta at 3 of 14
  columns (5..19, y = 5; least mu_i/delta = 0.116 at column 17), 4 of 19 and 1 of 12 (5..23, y = 5, 7), 4 of 25
  and 2 of 17 (5..29, y = 5, 7). "mu_i >= delta at every column of a class" is FALSE AS STATED with the
  instance 5..19, the class of the row 5, column 17 (i = 10). The sum over the columns (D <= 0) holds at every
  cell.
- At the last length with a start left: 5..29, y = 5, L = 42: C = 25, D = -9.107 (R +1.165, U -6.528,
  SF -3.744), slack 11.47; y = 7, L = 39: C = 17, D = -5.929 (R +0.898, U -9.863, SF +3.035), slack 11.45;
  y = 11, L = 29: D = -3.511 (U -8.636, SF +4.642), slack 11.41.
Mechanism. A phase of a row in two teeth covers two classes h = 3^-1 apart. A row that struck an earlier
fixed column has its phase fixed up to the classes it covers; on a new class it misses c_i for certain (U),
except when the second class of its phase is the class of c_i (then it strikes it: SFp > 0). In one tooth a
phase covers one class, so the second effect is absent and the shared classes (SFc) carried the gap
(session 57: SF 3.4 times U on 2..23); in two teeth the certain misses of the used-up rows carry it.

Scorecard.
- Owner (session 57): exact covering below the independent one at every cell: held (51 of 51). The
  shared-class part carries most of the gap: refuted (U at every cell; SF positive at 37 of 51).
- Mine: D < 0 at every cell: held. SF more than half: refuted (0.287, 0.235, 0.225). R > 0 at every cell:
  held. Need negative at every cell and least slack between 2 and 8: held (3.68, 4.35, 5.31). SFp negative at
  most cells: refuted (positive at every finite cell).

## 4. The ledger of line S, sessions 50 to 57

Kinds: K = kernel; KH = kernel with hypotheses (each named); W = written only; N = computed (counts, tables or
published bounds).

| session | PROVED entry | kind | where; the hypotheses |
|---|---|---|---|
| 50 | size form of M; the class machine; the columns at the mirror centre | W | |
| 50 | EL'(q) at 5..13; S2(q) at 5..29 | N | enumerations |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 (h(1) >= d, N(2) P <= N(1)^2) | K | `LineSK9Pairs.D1_tooth`, `D1_twin` |
| 51 | PH0; the need identity; R1 | K | `PH0`, `PH0_phase`, `need_identity`, `R1` |
| 51 | E | KH | `E_bound`; hypothesis NoShare(up; S, {y}); the run form (R_low = the rows p <= 3L + 1) W |
| 51 | the forms of the hazard; N(L) even | W | |
| 51 | the first lap, N(q) <= rho P for q > 10^7 | N | C_q < 1.4174 and the two estimates of Rosser and Schoenfeld |
| 52 | OnePrimeWalk | K | `OnePrimeWalk.lean` |
| 52 | C0 | KH + N | `C0_conditional` (the two Rosser–Schoenfeld bounds) for q >= 101; q <= 97 by the table |
| 52 | M1 one tooth with its exact sum; L d^2 | K | `M1_exact`, `M1_le`, with the pair law `pair_tooth` |
| 52 | the closed form of the shortfall (g / phi(g)^2) | W | |
| 52 | the pairs a multiple of r apart at most 1/r | K | `M1_multiples` |
| 52 | Var X <= L d (1 - d) | KH | the pair sums: `ranges_sum` with `M1_le`; hypothesis: the variance identity Var X = L d (1 - d) + 2 sum (L - j)(P(0, j) - d^2) |
| 52 | C1 two teeth (W_p(L) <= 4L/p; reduction to the rows up to 3L + 1) | W | |
| 52 | C2 | K | `C2_le`, `C2_ge` |
| 52 | GF at L <= 46 and L <= 10, every q | KH + N | C2 (K) on the machines of the rows below L/2 (one tooth) or up to 3L - 2 (two teeth), whose GF is the integer certificate (N; kernel evaluation sized in item 15) |
| 52 | C3; PAIR(1) | K; KH | `C3_window`, `C3_mean`; `PAIR_one` with the hypothesis E N_2 = (L - 2r) P(0, 2r), E C(X, 2) = sum (L - j) P(0, j) |
| 53 | (I1), (I2) | K | `I1`, `I2`, `I1_gen` |
| 53 | OS gives SB; OS gives TS; TS gives GF; SB gives the exponential form | K | `OS_gives_SB`, `OS_gives_TS`, `TS_gives_GF` (mean, mass, d < 1), `SB_gives_exp` |
| 53 | B2: OS through an easy row | K | `OS_easy` (d >= 0, |V| <= L; carries the next column) |
| 53 | B2: an independent row; one period | K (TS) + W (OS) | `indep_T`, `indep_TS`, `period_T`, `period_TS`; the coefficient forms W |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | KH + N | the easy-row step K; OS on 2..5 and 2..7 K (`os_2_3_5`, `os_2_7`); 2..11 to 2..23 and 5..5 to 5..23 N |
| 53 | B3: the recursion of T through any row | K | `T_any_row` (every column struck at t phases) |
| 54 | theorem A; G_q(z) >= (1/P_y) z^(delta X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts` |
| 54 | the gate in closed form | K | `gate_binomial`, `gate_binomial_at`, `gate_exp`, `gate_exp_at`, `K_ge_dI` |
| 54 | the step of rho (band factor) | W | |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law | K | `I3`; `delta_chain`, `delta_step`; the closed form of Delta_2 W |
| 54 | B3: D through an easy row; DK passes an easy row | K | `D_recursion`; `DK_easy` (P(Y = 1) = d on M) |
| 54 | DK: independent row; one period | KH (generating) + W (coefficients) | `indep_NC`, `indep_D` (the share of the next column of the thinned law), `period_NC` |
| 54 | NC at L <= 57 | N | DK cells on B_L and the gap tables |
| 54 | B4: D through any row | K | `D_any_row` |
| 55 | B1: which classes exceed which statement | K | `exceed_GF_iff`, `exceed_EXP_iff` (theta >= 0), `Z_LEM_necessary` |
| 55 | B2: Proposition R | K (a); KH + N (b) | `PropR_a`; `rho_lower` (the bounds of pi and of d_y), `PropR_b_LEM`, `PropR_b_GF_EXP`; the range of g and the grid N |
| 55 | B2 (c): kappa >= 0.895 exceeded | N | sieve counts and product bounds |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R; the identity of a band; Z_B; B6 | K | K2, K6, K4, K5 theorems |
| 56 | the two-term bound | K | `bonferroni_count`, `two_term`, `abel_blocks`, `abel_bound`, `block_majorant`; its instances N |
| 56 | theorem B; the instances of B2 to B4 | W + N | Rankin, the bounds of pi, theta and the product |
| 57 | A2_R; the gate with twin products | K | K2 theorems with `twinRow`; the gate lemmas take any d |
| 57 | lemma K2; theorem Z2 | K | `tail_twin`, `twin_one_each`, `theorem_Z_twin` |
| 57 | the instance of Z2 | KH + N | `exceeds_of_Z_twin`; C = 20,410,209 and the product bounds |
| 57 | the band identity in two teeth; the four-case count | K | `band_twin`; `four_case` (y1 <= y2, 6L + 1 below the squares) |
| 57 | theorem B in two teeth | W + N | as theorem B |

Written only after this session: the size form of M, the class machine, the mirror-centre columns
(session 50); the forms of the hazard, N(L) even, the run form of E (51); the shortfall closed form, C1 in two
teeth (52); the coefficient forms of the independent row and of one period for OS and DK (53, 54); the step
of rho, the closed form of Delta_2 (54); B4 of session 55 (the cut share); theorem B (56, 57).

## 5. Where line S stands

PROVED in the kernel for every q, added this session: OS and DK through an easy row; OS gives SB and TS; TS
gives GF; SB gives the exponential form; TS kept under independent strikes and one period further; the NC
forms under independent strikes and one period further; D1, PH0, the need identity, E, R1; the pair law,
M1 with its exact sum, the multiples of r, PAIR(1) on the pair sums; the recursions of T and D through any
row; the gate closed forms and the exceeding conditions; Proposition R (a) and (b) with the prime-count bounds
as hypotheses; the chain frame with its base on the row 2; the two-term bound; the four-case count; OS on
2..5 and 2..7 by kernel evaluation. 247 theorems in fifteen files, axioms propext, Classical.choice,
Quot.sound or fewer.
MEASURED (this session): the twin covering of the classes of the rows up to y on 5..19, 5..23, 5..29: exact
below independent at 51 of 51 cells, every class below the twin lemma (least slack 3.68, 4.35, 5.31), the
rows used up carrying the gap at every cell, every class empty before W.
FALSE AS STATED: mu_i >= delta at every column of a class (5..19, y = 5, column 17).
The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently (C0) N(W(q)) = 0. OPEN. The classes
of the rows up to y decide nothing at L = W (no start left); the term is the covering at L = W by all the
rows of the machine, each with phases on many columns.

## 6. Next test

The kernel: the coefficient forms left in item 6 (the coefficients of z^A T_L(z) + A (1 - d) z^(A-1) G_L(z)
and of (1 - theta)^2 T(theta + (1 - theta) z), through the identity theorem for polynomials), the run form of
E with the bound p > 3L + 1, and the machine identity E C(X, 2) = sum (L - j) P(0, j open), in that order.
The open node: the class covering in two teeth below the independent one is carried by the rows used up.
Pre-register next: the per-column statement in two parts on 5..19 to 5..29, (R_i + U_i <= 0) and
(SFp_i <= -U_i), at every column of every class, against the instance of section 3 where mu_i < delta;
then the R1 peel of the class covering (session 51, now `LineSK9Pairs.R1`): the free rows taken top first,
the sign of each row's own term (t/n) d' (t c(S) - sum over its phases on c_i of c'(S minus B_f)) on every
prefix of the fixed columns, to find an order in which every row term is nonnegative (the induction that would
prove D <= 0 for the classes).
