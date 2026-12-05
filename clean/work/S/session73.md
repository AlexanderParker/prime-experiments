# Session 73. Line S: the two legs as one walk, and part (ii) of step 3

Date: 2026-12-05. Owner's check of session 72: 0 differences (LineSK33Budget rebuilt alone, 6 theorems on the three
axioms, 0 sorryAx; ceilings 218 and 582 and the q = 19 share 0.558 recomputed). Step 3 stands: T3 is FW in class a.

Correction (session 74): FW at L2 is e <= L2 for every tuple (N(L2) = 0 with the kernel window Ico 0 L2, `FW_of_lt_two`; R(q) <= L2 - 1), so T3 is at N = L2. This file's earlier wording e < L2 and N = L2 - 1 is corrected below. The Part 2 runs below were made at N = L2 - 1 (90 and 114); the owner's re-run at N = L2 (91 and 115): (ii') at q = 29 holds at 35 of 35; at q = 31, 13 hold, 18 equal, 4 over by one. The (ii) instance stands at N = 91 (column 91 is not fixed in class 0, so U and the 5 hits are unchanged), and the (ii') instance a = 4, row 7 phase 3 stands at N = 115 (S = 49, |U| = 48; session 74). The conclusions are unchanged.

## 0. Pre-registration (written before any computation)

### Part 1, the pair walk

Setup (MirrorLegs): rows p = 5..q, P their product, leg e = the numbers 6n + e. Column n is open on leg e when no row
divides 6n + e. A step of a leg is a landing on an open column; an aligned column is open on both legs.

Do the kernel laws decide it? Mostly yes, by argument, no computation:
- A2 (the swap n -> P - n exchanges the legs) is one line from `row_dvd_P`: 6(P - n) + 1 = 6P - (6n - 1).
- Equal steps at the mirror follow from A2 and A1 by the involution n -> P - n on [0, P], with no count of residues.
- A palindrome of the step difference D(n) = k_R(n) - k_L(n) follows from A2 by the same involution on windows.
- An aligned column strictly inside (0, P) follows by an explicit construction: n a multiple of P/5 with n = 2 mod 5.
- The bound k_L(n*) + k_R(n*) <= n* + 1 at the first aligned column n* follows from the definitions.
- The first aligned column above home is the run end of the real tuple of line S (class a = 0, every phase 0). So
  n* <= L2(q) follows from FW(q). That step is OPEN: it is line S's T3 at one tuple.

Checks of the statements at small q (q = 5..19, P <= 1,616,615):
- C1. k_L(P) = k_R(P) = prod (p - 1). Predicted: 4, 24, 240, 2880, 46,080, 829,440.
- C2. D(P - n) = D(n - 1) for every 1 <= n <= P. Predicted: 0 exceptions.
- C3. The aligned columns in [0, P] number prod (p - 2) + 1. Predicted: 4, 16, 136, 1486, 22,276, 378,676 (arithmetic
  corrected before the run: 1485 x 15 = 22,275 and 22,275 x 17 = 378,675).
- C4. At each aligned a: k_L(P - a) = k_L(P) - k_R(a) and k_R(P - a) = k_R(P) - k_L(a). Predicted: 0 exceptions.
- C5. n*, k_L(n*), k_R(n*) equal the owner's A3 table, and k_L(n*) + k_R(n*) <= n* + 1. Predicted: 0 differences.
- C6. n* < L2(q) at q = 5..31 (corrected target: n* <= L2(q)). Predicted: n* <= 7 against L2 >= 2. A check at small q (an instance per q).

Refutation: any exception to C2 or C4 means the involution argument is wrong. The child to open if it fails: write
the swap on the open sets explicitly and find the column where it breaks.

### Part 2, part (ii) of step 3

Statement (ii): with N = L2(q) - 1, z = sqrt(N) and U the fixed columns of [1, N] open to the rows up to z, a row
p > z strikes at most (2/p)|U| + 2 columns of U, for every phase of p and every phasing of the rows up to z.

Argument check, before computing: the kernel laws do not decide it, and a short argument points to FALSE AS STATED
for large q:
- A row p > z strikes in each class a progression of k = ceil(N/p) or fewer terms, k about 0.4 ln^2 q at p near q.
- A row r up to z with r > 2k + 1 can be phased so that both of its classes miss all 2k terms: the terms occupy at
  most 2k residues mod r, and some residue c has c and c + h_r both outside them.
- So the phasing of the rows up to z can be chosen against one row p. Then the hits of p on U are about 2k times the
  density of the rows r <= 2k + 1 only, while (2/p)|U| + 2 is about 2k times the density of all rows up to z, plus 2.
- The first is larger by about a factor ln^2 z / ln^2 k, which grows without bound.

The argument needs a refuting instance. Prediction: one exists already at q = 29 (N = 90, z = 9, the only small row
is 7), with the row p = 29 hitting 5 or more columns of U against a bound near 4.7.

What (iii) needs is weaker than (ii). The phasing of the rows up to z is chosen once for all large rows, so the
quantity is, for each phasing of the small rows, sum over p > z of max over the phase of p of hits(p, U), against |U|.
- Statement (ii'): for every phasing of the rows up to z, sum over p > z of max over v of hits(p, v, U) < |U|.
- If (ii') holds at a q, the count proves FW(q) there.
- Prediction: (ii') fails at q = 29 and q = 31, with the sum between 1.3 |U| and 2.5 |U|. The rows above z have a
  count share of 0.71 at q = 29, and the per-row maximum exceeds the per-row average by at least a factor 1.5 when k
  is 3 to 13.
- Refutation: (ii') holding at q = 29 or 31. The child to open then: (ii') for every q.

Checks: q = 29 and q = 31 only, every class a, every phasing of the rows up to z, every phase of each row above z.

## 1. Results of the checks (`work/S/session73.py`)

Part 1, q = 5..19, every column of [0, P]:

| q | P | k_L(P) = k_R(P) | prod (p - 1) | C2 exceptions | aligned in [0, P] | prod (p - 2) + 1 | C4 exceptions | n*, k_L, k_R | D range |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 5 | 4 | 4 | 0 | 4 | 4 | 0 | 2, 1, 2 | [0, 1] |
| 7 | 35 | 24 | 24 | 0 | 16 | 16 | 0 | 2, 1, 1 | [-2, 0] |
| 11 | 385 | 240 | 240 | 0 | 136 | 136 | 0 | 3, 1, 2 | [-3, 1] |
| 13 | 5005 | 2880 | 2880 | 0 | 1486 | 1486 | 0 | 3, 1, 1 | [-5, 3] |
| 17 | 85,085 | 46,080 | 46,080 | 0 | 22,276 | 22,276 | 0 | 5, 2, 2 | [-8, 6] |
| 19 | 1,616,615 | 829,440 | 829,440 | 0 | 378,676 | 378,676 | 0 | 5, 2, 1 | [-13, 10] |

C1 to C5 hold with 0 exceptions, and C5 matches the owner's A3 table at every q. The explicit inside column t P/5
(t P/5 = 2 mod 5) is aligned at every q: 2, 7, 77, 2002, 17,017, 1,293,292. The swap n -> P - n exchanges the open
sets of the legs with 0 exceptions.

C6, with L2 computed exactly (Fractions):

| q | 5 | 7 | 11 | 13 | 17 | 19 | 23 | 29 | 31 |
|---|---|---|---|---|---|---|---|---|---|
| n* | 2 | 2 | 3 | 3 | 5 | 5 | 5 | 7 | 7 |
| L2(q) | 2 | 6 | 13 | 23 | 36 | 51 | 70 | 91 | 115 |
| (q + 1)^2 / 6 | 6.0 | 10.7 | 24.0 | 32.7 | 54.0 | 66.7 | 96.0 | 150.0 | 170.7 |

The corrected statement "n* <= L2(q)" holds at q = 5..31, with equality at q = 5: n* = L2(5) = 2. The machine 5..5 has
no free rows, so the run of class a = 0 ends at the first fixed column, 2. A first pass with floating-point L2 gave
L2(5) = 1 (5 (2/5) = 2 rounds below 2); the exact value is 2.

## 2. Part 1: the two legs as one walk

The owner's question: "for the left and right path using the mirror, individually both are proved, is there a point
where the left and right align on a twin? At how many steps of each".

The answer: yes. The legs align at the mirror P, and both reach it after the same number of steps, prod (p - 1).
Before the mirror they align at prod (p - 2) - 1 columns, placed symmetrically about P/2. The first of these, n*, is
the end of line S's run for the real tuple. Where n* lies is FW at that one tuple.

### 2.1 The state and the rule (PROVED)

The pair walk has one state per row: the counter c_p(n) = (n - L_p) mod p, the columns since row p's last strike on
the left leg (L_p = 6^-1 mod p). The rule per column is c_p -> c_p + 1 mod p for every row at once.

Row p strikes:
- the left cell of column n iff c_p = 0;
- the right cell iff c_p = p - h_p, with h_p = 3^-1 mod p (`MirrorLegs.twin_cell_iff`).

So:
- a column is a left step iff no counter is 0;
- it is a right step iff no counter is at p - h_p;
- it is aligned iff every counter avoids both values.

Equivalently, the state is the point (n mod p) of the torus, the product over rows of Z/p. The walk moves by +1 on
every coordinate and has period P. Row p's two struck classes are 6^-1 (left) and -6^-1 (right): the negatives of each
other.

### 2.2 The turn about the mirror (PROVED, kernel)

The turn n -> P - n is the torus map x -> -x. It exchanges each row's two struck classes, so it exchanges the legs:
- `leg_swap`, `leg_swap'` (A2): the left leg is open at n iff the right leg is open at P - n, for n <= P. One line:
  6(P - n) + 1 = 6P - (6n - 1), and every row divides P.
- `aligned_swap`: the aligned columns are symmetric about P/2.

The step counts follow by the same involution, with no count of residues:
- `window_swap`: the left leg's open columns in [a, b] and the right leg's in [P - b, P - a] are equal in number.
- `steps_mirror`: the legs take the same number of steps from home to the mirror. This uses `window_swap` on [0, P]
  and the two aligned ends, home (`home_open`) and the mirror (`mirror_home`).
- `steps_palindrome_left`, `steps_palindrome_right`: for 1 <= n <= P,
  - k_L(P) = k_L(n - 1) + k_R(P - n) + 1;
  - k_R(P) = k_R(n - 1) + k_L(P - n) + 1.
- `step_diff_palindrome`: the step difference D(n) = k_R(n) - k_L(n) satisfies D(P - n) = D(n - 1). Read back from
  the mirror, the difference walk is the walk from home shifted by one column.
- `mirror_steps_aligned`: at an aligned column a, the left leg reaches P - a after k_L(P) - k_R(a) steps and the right
  leg after k_R(P) - k_L(a). The steps at every aligned column of the upper half are read from the lower half.

The common value k_L(P) = k_R(P) = prod (p - 1) is PROVED by the CRT count: each row leaves p - 1 classes open on one
leg. The kernel holds the equality; the value is written.

### 2.3 Alignment before the mirror (PROVED, kernel; the count is written)

- `aligned_inside`: for q >= 5 the column t P/5 is aligned, where t in {1, 2, 3, 4} makes it 2 mod 5:
  - every row other than 5 divides it, so it leaves 6n - 1 and 6n + 1 at -1 and +1 mod that row;
  - at n = 2 mod 5, row 5 sees 11 and 13, that is 1 and 3 mod 5.

  This uses `P_eq` (P = 5 Q) and `five_not_dvd_Q`.
- `first_aligned`: the first aligned column n* above home exists, and n* < P.
- By the CRT count (written), the aligned columns in [0, P] number prod (p - 2) + 1. So prod (p - 2) - 1 lie strictly
  inside: 2, 14, 134, 1484, 22,274, 378,674 for q = 5..19 (C3).

### 2.4 The steps at the first alignment (PROVED, kernel)

- `steps_first_aligned`: below n* each column is open on at most one leg. So k_L(n*) + k_R(n*) <= n* + 1: the two
  legs together take at most n* + 1 steps to reach the first twin column, and each takes at least 1.
- The owner's A3 values are the exact counts: (k_L, k_R) = (1, 2), (1, 1), (1, 2), (1, 1), (2, 2), (2, 1), (1, 1),
  (1, 3), (1, 2) for q = 5..31.
- No ratio of k_L to k_R is forced. The difference D(n*) lies in [-(n* - 1), n* - 1].

### 2.5 Where n* lies: the bridge to line S (PROVED, written), and the step that stands OPEN

Line S's real tuple is:
- class a = 0 of row 5, whose strikes are 6n - 1 at n = 1 mod 5 and 6n + 1 at n = 4 mod 5, so the fixed columns
  are the columns open to row 5;
- every free row 7..q at its real phase, striking n = 6^-1 and n = -6^-1 mod p.

So a column is aligned iff it is fixed and open to every free row. The run of the real tuple from home ends at the
first aligned column: e(real) = n*. It follows that n* <= the run end of the top peak, and so:
- FW(q) implies n* <= L2(q) (q >= 5).
- With L2(q) < (q + 1)^2 / 6 (MEASURED: q = 7..31 above, and the session 72 values up to q = 1,000,003: 75,821,028
  against 1.7 x 10^11; 0 exceptions), it also implies 6n* + 1 < (q + 1)^2.
- Then 6n* - 1 and 6n* + 1 are a twin pair in (q, (q + 1)^2) (`window_prime`). This is A5.

The real tuple is the only tuple symmetric under the turn (PROVED, written):
- Row p's classes {u, u + h} are carried to {-u, -u - h}.
- The sets are equal iff u = -u - h, that is u = -6^-1 (the alternative u = -u would need h = -h, which is impossible
  for odd p with h != 0).
- For row 5 the classes {1 - a, 4 - a} are carried to {a - 1, a - 4}, equal iff a = 0.

So the mirror walk of the owner's question is line S at its single mirror-symmetric tuple.

**The step that stands OPEN** (ROOT at one tuple). For every q >= 5, n*(q) <= L2(q): the run of the real tuple
from home ends at or before L2(q). This is T3 restricted to the mirror-symmetric tuple. Measured: n* = 2..7 against
L2 = 6..115 at q = 7..31.

Next test of the pair walk: whether the turn symmetry forces an early aligned column. In the symmetric tuple the
aligned columns come in pairs ±n about home, and the counters satisfy c_p(-n) = -c_p(n) - 2 L_p. Write what this
symmetry forces on the first aligned column, before any computation.

## 3. Part 2: part (ii) of step 3

### 3.1 Statement (ii): FALSE AS STATED

The instance:
- q = 29, N = 90, z = 9, class a = 0;
- row 7 at phase 0, striking x = 0 and x = 5 mod 7, which leaves |U| = 39;
- row 29 at phase 22, with h = 10, striking x = 22 and x = 3 mod 29.

Row 29 then strikes 5 columns of U, namely 3, 22, 32, 80 and 90. The bound is (2/29) 39 + 2 = 4.69.

Exceptions:
- At q = 29: 42 (class, phasing, row, phase) triples, by row 11: 20, 17: 10, 29: 12.
- At q = 31: 42, by row 11: 30, 17: 12. The largest is row 11 at phase 10 with 11 hits against 10.73.

The mechanism (written, for every q): the rows up to z are phased once, and they can be phased against one row p
above z. A row r up to z with r > 2k + 1 has a phase whose two classes miss all 2k terms of p in [1, N], where
k = ceil(N/p). Then the hits of p on U follow the density of the rows up to 2k + 1 only, and exceed (2/p)|U| + 2 for
large q.

### 3.2 The quantity (iii) uses: statement (ii')

The rows up to z share one phasing, so what the count needs is (ii'): for every phasing of the rows up to z,

  S = sum over p > z of max over v of hits(p, v, U) < |U|.

If (ii') holds at q, no tuple strikes all of E_N, which is T3 at q.

PROVED (written), the averaging identity: for each row p > z, the sum over v of hits(p, v, U) is 2|U|, since each
column x of U lies in exactly the two phases v = x and v = x - h. So max over v >= 2|U|/p, and S >= s_big |U|.

Measured, against the pre-registered prediction:
- q = 29: (ii') holds at all 35 phasings (5 classes x 7 phases of row 7). S/|U| runs from 0.923 (36/39) to 0.975
  (39/40). So the count proves T3 at q = 29 in every class: no tuple strikes all fixed columns of [1, 90]. This is an
  instance at q = 29, a second certificate beside the session 70 peak enumeration.
- q = 31: (ii') holds at 11 of 35 phasings. It fails at 24: S = |U| at 18 of them and S = |U| + 1 at 6. The largest
  is a = 4 with row 7 at phase 3: S = 49, |U| = 48.
- The prediction (fails at q = 29 and 31, S/|U| between 1.3 and 2.5) is refuted: (ii') holds at q = 29 and fails at
  q = 31 by at most one column.

(ii') for every q is FALSE AS STATED, with the instance q = 31, a = 4, row 7 phase 3. For large q it fails at every
phasing, by the averaging identity, once s_big >= 1 (s_big = 0.839 at q = 10^6; the Mertens estimate puts the crossing
near q = 10^11 to 10^12).

### 3.3 How (i), (ii) and (iii) combine

Bounds row by row close step 3 at q exactly when (ii') holds at every phasing. That is so at q = 29, not at q = 31,
and not for large q. What is left is joint. At a phasing with S >= |U|, a cover needs every row above z within
S - |U| of its maximum, and the rows' hits on U disjoint up to S - |U| columns. Two rows above z with p p' > N meet at
most once per pair of classes in [1, N], so at most 4 common columns. Step 3 for every q stands at the joint
statement: the near-maximal phases of the rows above z cannot be made disjoint on U.

## 4. The kernel: `LineSK34Legs`

`C:/dev/primes/proofs/LineSK34Legs.lean` imports `MirrorLegs`. It has 19 theorems:
- `leg_swap`, `leg_swap'`, `aligned_swap`, `window_swap`, `count_from_zero`, `split_count`, `steps_mirror`;
- `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `steps_open`, `mirror_steps_aligned`;
- `five_mem`, `P_eq`, `five_not_dvd_Q`, `aligned_of`, `aligned_inside`, `first_aligned`, `steps_first_aligned`.

It also defines `Aligned`, `steps` and `Q`. Built alone with one thread: 0 errors, 0 warnings, after four fixes
(beta-reduction before omega, `if_pos` deprecated, `steps_mirror` missing from one omega, a `0 + 1` goal closed by
rfl).

Audit (`LineSAxioms.lean`, regenerated): 490 theorems in 37 files, 0 sorryAx, 0 errors. The 19 new theorems use
propext, Classical.choice and Quot.sound. Output: `work/S/session73_axioms.txt`.

## 5. The ledger of line S, sessions 50 to 73

Kinds: K = kernel; KH = kernel with hypotheses (each named); W = written only; N = computed.

| session | PROVED entry | kind | where; the hypotheses |
|---|---|---|---|
| 50 | size form of M; the class machine; the columns at the mirror centre | W | |
| 50 | EL'(q) at 5..13; S2(q) at 5..29 | N | enumerations |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 | K | `LineSK9Pairs.D1_tooth`, `D1_twin` |
| 51 | PH0; the need identity; R1 | K | `PH0`, `PH0_phase`, `need_identity`, `R1` |
| 51 | E | KH | `E_bound`; hypothesis NoShare(up; S, {y}) |
| 51 | E, run form (up = the rows above 3L + 1) | K | `LineSK17RunE.E_run_twin`, `E_run_tooth`; NoShare derived from `twin_one_each_sharp` (exact: `sharp_example`) |
| 51 | the forms of the hazard | W | |
| 51 | N(L) even (L >= 1) | K | `LineSK22Even.Nwin_twin_even`, `Nwin_le_one` (rows p >= 5; primality and coprimality not used) |
| 51 | the first lap, N(q) <= rho P for q > 10^7 | N | C_q < 1.4174 and the two estimates of Rosser and Schoenfeld |
| 52 | OnePrimeWalk | K | `OnePrimeWalk.lean` |
| 52 | C0 | KH + N | `C0_conditional` (the two Rosser–Schoenfeld bounds) for q >= 101; q <= 97 by the table |
| 52 | M1 one tooth with its exact sum; L d^2 | K | `M1_exact`, `M1_le`, with `pair_tooth` |
| 52 | the closed form of the shortfall (g / phi(g)^2) | W | |
| 52 | the pairs a multiple of r apart at most 1/r | K | `M1_multiples` |
| 52 | E C(X, 2) = sum (L - j) P(0, j open) | K | `LineSK18PairSum.choose_two_tooth` (rows p > 0); `choose_two_mean` for any shift-invariant pair law |
| 52 | Var X <= L d (1 - d) | KH | `ranges_sum` with `M1_le`; hypothesis: the variance identity (its pair part is now `choose_two_tooth`; E X^2 = E X + 2 E C(X, 2) and E X = L d not assembled) |
| 52 | C1 two teeth | W | |
| 52 | C2 | K | `C2_le`, `C2_ge` |
| 52 | GF at L <= 46 and L <= 10, every q | KH + N | C2 (K) on the machines of the rows below L/2 (one tooth) or up to 3L - 2 (two teeth), whose GF is the integer certificate (N) |
| 52 | C3; PAIR(1) | K; KH | `C3_window`, `C3_mean`; `PAIR_one` with the hypothesis E N_2 = (L - 2r) P(0, 2r) (E C(X, 2) now K) |
| 53 | (I1), (I2) | K | `I1`, `I2`, `I1_gen` |
| 53 | OS gives SB, TS; TS gives GF; SB gives the exponential form | K | `OS_gives_SB`, `OS_gives_TS`, `TS_gives_GF` (mean, mass, d < 1), `SB_gives_exp` |
| 53 | B2: OS through an easy row | K | `OS_easy` (d >= 0, |V| <= L) |
| 53 | B2: an independent row; one period (TS and OS) | K | `indep_T`, `indep_TS`, `period_T`, `period_TS`; coefficients `LineSK16Coeff.period_Tk`, `period_OS` (A = d P, A <= P, the law moved up by A), `indep_OS` (the thinning G_b(z) = G_a(theta + (1 - theta) z)) |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | KH + N | the easy-row step K; OS on 2..5 and 2..7 K on the machine (`os_2_3_5_machine`, `os_2_7_machine` through `osAt_link`); 2..11 to 2..23 and 5..5 to 5..23 N |
| 53 | B3: the recursion of T through any row | K | `T_any_row` |
| 54 | theorem A; G_q(z) >= (1/P_y) z^(delta X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts` |
| 54 | the gate in closed form | K | `gate_binomial`, `gate_binomial_at`, `gate_exp`, `gate_exp_at`, `K_ge_dI` |
| 54 | the step of rho (band factor) | K | `LineSK23DeltaRho.Phi_step` (r prime, the rows below primes other than r), `rho_step` (L > 0, Phi(L) != 0) |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law; the closed form of Delta_2 | K | `I3`; `delta_chain`, `delta_step`; `LineSK23DeltaRho.delta_two` (every z), `delta_two_tilt` |
| 54 | B3: D through an easy row; DK passes an easy row | K | `D_recursion`; `DK_easy` (P(Y = 1) = d on M) |
| 54 | DK: independent row; one period | K (period); KH (independent) | `period_Dk`, `period_DK`; `indep_NC`, `indep_D`, `indep_DK` (hypotheses: the share of the next column of both laws, the thinning of both) |
| 54 | NC at L <= 57 | N | DK cells on B_L and the gap tables |
| 54 | B4: D through any row | K | `D_any_row` |
| 55 | B1: which classes exceed which statement | K | `exceed_GF_iff`, `exceed_EXP_iff` (theta >= 0), `Z_LEM_necessary` |
| 55 | B2: Proposition R | K (a); KH + N (b) | `PropR_a`; `rho_lower` (the bounds of pi and of d_y), `PropR_b_LEM`, `PropR_b_GF_EXP`; the range of g and the grid N |
| 55 | B2 (c): kappa >= 0.895 exceeded | N | sieve counts and product bounds |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R; the identity of a band; Z_B; B6 | K | K2, K6, K4, K5 theorems |
| 56 | the two-term bound | K | `bonferroni_count`, `two_term`, `abel_blocks`, `abel_bound`, `block_majorant`; its instances N |
| 56 | theorem B; the instances of B2 to B4 | W + N | Rankin, the bounds of pi, theta and the product |
| 57 | A2_R; the gate with twin products | K | K2 theorems with `twinRow` |
| 57 | lemma K2; theorem Z2 | K | `tail_twin`, `twin_one_each`, `theorem_Z_twin` |
| 57 | the instance of Z2 | KH + N | `exceeds_of_Z_twin`; C = 20,410,209 and the product bounds |
| 57 | the band identity in two teeth; the four-case count | K | `band_twin`; `four_case` (y1 <= y2, 6L + 1 below the squares) |
| 57 | theorem B in two teeth | W + N | as theorem B |
| 59 | the twin covering of the aligned classes below independent | N | 51 cells |
| 60 | F3: the class average and the reduction | K | `LineSK15Classes.class_average`, `exactC_eq_c`, `F3_reduction`, `F3_period`, `F3_twin`, `exists_class_above` |
| 60 | GF of the row 5 alone, every L, every z >= 0 | K | `row_five_base` |
| 60 | GF of the rows 5, 7 at L <= 200 at the tilts | N | exact rationals |
| 60 | D_f <= 0 at every class of y = 5, 7, every L <= W | N | 5..19 to 5..29, the chain gated against the runs count |
| 60 | R_i + U_i <= 0 at every column (mu^U_i >= delta) | K | `LineSK20Chain.muU_twin` (rows p >= 2; any class, any column, any marking of the old rows), from `harris`, `monP_cover`, `Elev_chain_ge`, `chain_ge`, `muU_ge` |
| 61 | the twin lemma at L from D_f <= 0 at the five classes of the row 5 | K | `LineSK19Compose.twin_from_row5` (rows prime, distinct); `Nwin_row5` |
| 61 | below one start: lemma at L = N(L) = 0 = every class empty = D_f <= 0 at every class | KH | `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`; hypothesis P (1 - d)^L < 1 |
| 61 | a class with a start left has D_f > 0 | KH | `class_left_above` (`c_ge_inv`, `class_pow_le`); hypothesis P (1 - d)^L < 1 |
| 61 | the per-class form of FW at W | KH | `FW_classes_C0`; hypotheses: the two bounds of Rosser and Schoenfeld, q >= 101 (as `C0_conditional`) |
| 61 | the rows above 3L + 1 cover at most independently (the rest of the split >= 0) | K | `LineSK21Split.rest_nonneg` (big rows prime, p >= 5, p >= 3L + 2) |
| 61 | the prefix slack s_f(i) >= 0 along every class of y = 5, 7 | N | 5..19 to 5..29, gated against the runs count |
| 61 | every drop of s_f at y = 5 covered by the gains of the earlier columns sharing a class or a phase with it (T1h) | N | 57 spending columns on 5..19 to 5..29, 0 exceptions |
| 62 | a drop needs a link: no phase on c and an earlier column gives mu >= delta | K | `LineSK24Link.no_link_no_drop` (any rows, any phases; no primality) |
| 62 | T3h (each gain paid once, forward, by a linked row) gives s_f >= 0 at every prefix | K | `t3h_prefix` |
| 62 | T3h on the five classes of the row 5 | N | 5..19, 5..23, 5..29, 57 drops, 0 exceptions (maximum flow and oldest-first) |
| 62 | N(L) <= P (1 - d)^L < 2 gives N(L) = 0; N does not increase with the window; FW from the lemma at one L <= W | K | `FW_of_lt_two`, `Nwin_anti`, `FW_two` (rows p >= 5, L >= 1) |
| 62 | the C0 form with the factor 2 | K | `lt_two_of_rate` |
| 62 | the lemma at L is D_f <= 0 at the five classes, below two starts | KH | `FW_iff_classes_two`; hypothesis P (1 - d)^L < 2 |
| 62 | the least L with P (1 - d)^L < 2 | N | 51, 70, 91 against W = 57, 84, 135 (q = 19, 23, 29); table q = 5..131 |
| 63 | the class covering does not depend on the order of the chain (H1) | K | `LineSK25Order.chainProd_eq`, `chainProd_order` (every row with a phase, every prefix with a start left), `c_empty`, `telescope` |
| 63 | negative windows of a row-5 class need the row 7 (link distance 2) | N | 587 sets F of primes 7..53, prod F <= 2e5: 225 of 225 sets with the row 7, 0 of 362 without |
| 63 | an order with every prefix >= 0 exists iff the window is >= 0 | N | the test family, 176 of 176 windows, exact subset search |
| 63 | the greedy order keeps every prefix >= 0, and T3h holds in it | N | the test family, 176 of 176 (recorded as computed) |
| 63 | every negative window has a free row p > L (H2) | N | 677 of 677; 3 of 14,900 windows with every free row p <= L |
| 64 | at L >= p every phase of the row p strikes two columns of the window | K | `LineSK26Real.twin_two_strikes` (p prime, p >= 5), with `six_ne_zero`, `two_ne_zero_zmod` |
| 64 | at L >= q no row reaches 3L + 2 (the rest of the split is empty) | K | `no_rows_above` |
| 64 | the comb sum of C1 split by the part of g on the rows above L | K | `comb_split` |
| 64 | both groups of the split <= 0 (H_1: the rows <= L alone; H_rest) | N | every L <= 250, every prime q in [L, 3L + 1], 10,812 cells, 0 exceptions |
| 64 | at L >= q the link losses of a class stay below its R + U gains (Lambda <= G, losses / G <= 0.784) | N | 5..19, 5..23, 5..29, every alive L >= q, 136 cells, 0 exceptions |
| 64 | every class of the row 5 empty below the factor-2 L | N | from L = 25, 34, 43 against 51, 70, 91 (q = 19, 23, 29); 24 and 33 gated by the direct sieve |
| 65 | the longest struck run of 5..19, 5..23, 5..29 is 24, 33, 42 | N | the open columns built by the Chinese remainder theorem over the whole period |
| 65 | U1: 1 - mu_k <= (1 - mu^U_k) + beta_k, the loss at a linked column at most the share on a linking phase | K | `LineSK27Death.union_core`, `union_bound` (any rows under `RowOK`, `FreshInv`), `union_twin` (rows prime >= 5; old rows with their phases on c striking E), with `rowOK_chain`, `allOK_twin`, `freshInv_cover` |
| 65 | the death move: at a column every alive tuple leaves open, every one-row move onto it opens a pin of that row | K | `death_move` (valid tuples), `strike_has_row`, `valid_set`, `opn_set_hit`, `opn_set_pin` |
| 65 | two teeth: a phase is fixed by one column in each of its classes; the other phases on one class are the neighbours f -+ 3^-1 | K | `twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus` (p prime >= 5) |
| 65 | the law of the death (X(c) iff the class survives c; the class dies where Y(c)) | K + W | the parts above; the assembly over tuples written |
| 65 | rigidity is kept as the window grows; a rigid tuple dies at its own first open fixed column | W | |
| 65 | at the death every row has a pin at a non-link distance; every alive tuple rigid on 5..23, 5..29 | N | 1,275, 66, 35 pairs; 11 of 11, 5 of 5 tuples (1 of 255 on 5..19) |
| 66 | U1 in two teeth with K20's old marking: no hypothesis beyond the rows prime >= 5 | K | `LineSK28Rigid.oldOK_of_old`, `union_twin_old` (with `twin_hit_shift`) |
| 66 | a one-row move keeps E struck iff the new phase strikes every pin of the row | K | `move_keeps_iff` (with `opnOff`, `opn_set_eq`) |
| 66 | the death law over tuples: the class dies at c iff no valid alive tuple has a one-row move onto c keeping E struck; iff every such move misses a pin | K | `death_iff`, `death_iff_pins` (any rows) |
| 66 | alive and pins persist as the window grows; a rigid row has no move at any larger window | K | `alive_mono`, `pin_persist`, `rigid_persist` |
| 66 | two teeth: the row strikes c iff c is congruent to one of its two pins; the phase is the only one on both pins; a rigid tuple has no alive one-row neighbour | K | `twin_hit_pins`, `rigid_phase_unique`, `rigid_no_move`, `rigid_isolated` (p prime >= 5) |
| 66 | a rigid tuple ends its run at the first fixed column congruent to no pin modulo its row | K | `rigid_run` (with `opn_iff_rows`); check 17 of 17 |
| 66 | the placement in first-pin order holds at every step where g_k is a pin | W | section 2.3 |
| 66 | at the death the rigid point lies 2 to 7 columns before c*; the pins are 83 to 92 per cent of E | N | 17 rigid tuples on 5..19, 5..23, 5..29 |
| 67 | the mirror walk on the leg e, one proof for both legs, no factor step: home open; the mirror image 6P + e of the other leg's home on the leg e and open; the first stop at a column at most P; an open number below (q + 1)^2 a prime above q | K | `MirrorLegs.leg_walk` (`home_open`, `mirror_home`, `first_stop`, `window_prime`) |
| 67 | the landing of a leg below (q + 1)^2 iff a prime of that leg in (q, (q + 1)^2); one leg lands by Bertrand; both legs land for 5 <= q < 788537 | K | `lands_iff_first`, `lands_iff_prime`, `one_leg_lands`, `both_legs_land_upto` |
| 67 | the pair shift: row p strikes the right cell at n iff the left cell at n + h_p; the version n - h_p false | K | `shift_law`, `shift_minus_false` |
| 67 | a row leaves both cells of a column open iff the columns since its last left strike are neither 0 nor p - h_p | K | `twin_cell_iff` (p prime >= 5); check 0 of 412 columns |
| 67 | row 5 strikes a cell next to every twin column, by the class mod 5; two neighbouring twin columns start at n = 2 mod 5 | K | `twin_neighbour_five`, `quad_class_five`; check 0 of 112 twins |
| 67 | the columns h_p back from a right strike and h_p on from a left strike are free of the row on both legs | K | `back_column_free`, `fore_column_free` |
| 67 | the gap words of the twins on 5..5 to 5..29: equal stops 0.471, alternation 0.226, one-row blocks 0.596 to 1.0 | N | 104 gaps, 112 twins |
| 68 | (e) of the mirror walk for every q >= 5: the first stop of each leg in the window and a prime above q | KH | `MirrorLegs.leg_walk_lands` (hypothesis `LegsLand`; prior art Breusch 1932) |
| 68 | (e) for 5 <= q < 788537 | K | `MirrorLegs.both_legs_land_upto` |
| 68 | the one-class move: a row pinned in one class keeps every pin at the neighbour phase f - h or f + h; the tuple has an alive one-row neighbour | K | `LineSK29Move.one_class_move`, `one_class_neighbour` (with `twin_hit_minus_move`, `twin_hit_plus_move`, `not_dvd_h`) |
| 68 | the placement law at the pin steps | K | `placement_pin_step` (any rows, any linear order) |
| 68 | a rigid tuple of m twin rows has 2m distinct pins: 2m <= \|E\| | K | `pins_card` (with `opnOff_other`) |
| 68 | every run ends at the class death or before | K | `dies_ends` |
| 68 | a tuple rigid at r: e - r <= c*(a) - f_2m(a) | W | section 4, steps 1 to 4 (from `rigid_run`, `dies_ends`, `pins_card`) |
| 68 | a tuple rigid at r ends its run before r + q; at most three struck fixed columns after r | N | every tuple of every class on 5..19, 5..23, 5..29: 91 tuples with a rigid point, e - r0 at most 2, 5, 7, 0 exceptions |
| 69 | the window of a rigid tuple: a column is open iff it is congruent to no pin; the run ends at the class death c or before; 2m <= \|E\|; r is at least the 2m-th fixed column | K | `LineSK30Window.rigid_window` (valid tuple, a pin in each class over E = {x in Fx \| x <= r}, the class dying at c; no alive hypothesis) |
| 69 | at a class death every row of every valid alive tuple has a pin, and each phase of the row on c misses one | K | `death_row_pinned` (with `twin_phase_on`) |
| 69 | every column has a phase of the twin row on it (p prime, p >= 5) | K | `twin_phase_on` |
| 69 | a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end | K | `one_class_neighbour` with E = the fixed columns below e; 0 exceptions in 1781 + 47 moves |
| 69 | the neighbour passes e iff e is congruent to the moved row's new residue (u - h after an A-move, u + 2h after a B-move); passing e it ends at c* | N | every tuple with e >= c* - 2 on 5..19, 5..23, 5..29 (120 neighbours pass e, all to c*) |
| 69 | a tuple with a rigid point strikes at most R2 fixed columns after r0 (T2) | N | 91 tuples on 5..19, 5..23, 5..29, 0 exceptions; no map (section 2.3) |
| 70 | N1: a tuple with a row pinned in one class over the fixed columns below e has a valid one-row neighbour u' != f striking all of them, open only at e or later | K | `LineSK31Peak.neighbour_end_ge` (no hypothesis that the tuple strikes those columns) |
| 70 | the peak law: every row of a peak has a pin below e, and every phase of that row on e misses one of its pins | K | `peak_row_pinned` (`IsPeak`, `EndsAt`) |
| 70 | a peak of m rows has m distinct pins: m <= \|E\|, e at least the (m+1)-th fixed column | K | `peak_card` |
| 70 | every run end is at most the end of some peak; the walk along moves that pass e terminates | KH | `exists_peak_above` (hypothesis: every valid tuple leaves some column of the finite set Fx open), with `exists_end` |
| 70 | in a class dying at c, every tuple ending at c is a peak and every run end is at most c: c* is the largest peak end | K | `death_peak` |
| 70 | a tuple ending at e is a peak iff every row is pinned and every row pinned in one class only has its new residue (u - h, u + 2h) off e | W | section 1, from `move_keeps_iff` (gates (c), (d): 8080 covers and the peaks at c* - 1, c* - 2 checked by the definition) |
| 70 | the least peak end is the (m+1)-th fixed column, and every least peak is an exact partition (one pin per row, k = m) | N | all 15 classes of 5..19, 5..23, 5..29 |
| 70 | the peaks: 5529, 41,730, 400,634; rigid share 0.054, 0.067, 0.015 per cent; mode of k is m - 1 | N | every peak of 5..19, 5..23, 5..29 by the cover search from the pins |
| 70 | on 5..29, c* - 1 (classes 0, 1) is struck by row 13 alone in class A for the one tuple alive there | N | session 65 tuples; `work/S/session70a.py` |
| 71 | the peak test: a valid tuple ending at e is a peak iff every row has a pin below e and every row with all pins in one class has its new residue off e | K | `LineSK32PeakIff.peak_iff` (h_p with p \| 3h - 1), with `one_class_onto`, `hit_zmod`, `exists_shift` |
| 71 | a row pinned in both classes has no phase on e whose move keeps E struck | K | `both_pinned_passes` |
| 71 | in a class dying at c, every run end lies below the end of a pinned tuple ending at c or before, and every tuple ending at c is pinned: c is the largest end of a pinned tuple | KH | `cstar_pinned` (hypothesis: every valid tuple leaves some column of Fx open) |
| 71 | a peak is a local maximum of the run end under one-row moves | K | `peak_local_max` |
| 71 | a one-row neighbour that ends below the tuple's end is never a peak; two peaks with different ends are never one-row neighbours | K | `no_descent` (with `opnOff_of_opn`) |
| 71 | at a peak, D (the columns struck twice or more) <= the fixed columns in [f_{m+1}, e) < e - f_{m+1} for e >= f_{m+1} + 2 | W | section 4, from `peak_card` |
| 71 | the peaks at c* on 5..23 and 5..29 (and at c* - 2) have D = 2 to 4, and every such column is the residue repeat of a pin | N | 11 + 26 and 5 + 3 peaks; on 5..19, 205 of 255 and 189 of 246 |
| 72 | F1: five consecutive terms of a progression of difference p coprime to 5 hold exactly three fixed columns; of k terms at most 3 floor(k/5) + min(3, k mod 5) | K | `LineSK33Budget.block_three`, `fixed_ap_blocks`, `fixed_ap_le` |
| 72 | the strike identity: when E is struck, the strikes summed equal \|E\| + the sum over E of (mult - 1) | K | `strike_identity` |
| 72 | the bare count: if s(q) < 1 then e - 1 <= (4 + 6m)/(1 - s(q)); 218 and 582 at q = 19, 23, above L2 = 51, 70 | W | section 1, steps 1 and 2 |
| 72 | O >= (pair coincidences) - (triple coincidences) in E; a pair forces at least 3 floor(floor(N/(p p'))/5) fixed coincidences per class, none when p p' > N | W | section 1, 3b (from `fixed_ap_blocks` with difference p p', and mult - 1 >= C(mult, 2) - C(mult, 3)) |
| 73 | A2: the turn n -> P - n exchanges the legs; the aligned columns are symmetric about P/2 | K | `LineSK34Legs.leg_swap`, `leg_swap'`, `aligned_swap` |
| 73 | equal steps at the mirror; k_L(P) = k_L(n - 1) + k_R(P - n) + 1 and its mirror; D(P - n) = D(n - 1); the steps at P - a for aligned a | K | `window_swap`, `steps_mirror`, `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `mirror_steps_aligned` (1 <= n <= P) |
| 73 | an aligned column strictly inside (0, P), t P/5 = 2 mod 5; the first aligned column n* exists, n* < P; k_L(n*) + k_R(n*) <= n* + 1 | K | `aligned_inside`, `first_aligned` (q >= 5), `steps_first_aligned` |
| 73 | n* is the run end of line S's real tuple (class a = 0, real phases), so FW(q) implies n* <= L2(q); the real tuple is the only tuple symmetric under the turn | W | section 2.5 |
| 73 | the averaging identity: sum over v of hits(p, v, U) = 2 \|U\| for every row p > z, so the sum of the row maxima is at least s_big \|U\| | W | section 3.2 |
| 73 | T3 at q = 29 by count: at all 35 phasings of the rows up to z the row maxima above z sum below \|U\| (instance) | N | section 3.2 |

FALSE AS STATED this session:
- (ii), a row p > sqrt(N) strikes at most (2/p)|U| + 2 columns of U for every phasing. Instance: q = 29, a = 0, row 7
  phase 0, row 29 phase 22: 5 hits (3, 22, 32, 80, 90), |U| = 39, bound 4.69.
- (ii') for every q, the row maxima above z sum below |U| at every phasing. Instance: q = 31, a = 4, row 7 phase 3:
  sum 49, |U| = 48.
- (withdrawn in session 74: the target is n* <= L2(q), which holds at q = 5 with equality, n* = L2(5) = 2.)

## 6. Where line S stands

PROVED in the kernel this session: the two legs as one walk (`LineSK34Legs`, 19 theorems): the turn exchanges the
legs; equal steps at the mirror; the step-difference palindrome; an aligned column strictly inside (0, P); the bound
on the steps at the first alignment. The kernel holds 490 theorems in 37 files, on the axioms propext,
Classical.choice and Quot.sound or fewer.

Part 1 stands at: for every q >= 5, n*(q) <= L2(q). This is T3 at the single mirror-symmetric tuple, and it is
OPEN.

Step 3 stands at the joint statement: at every phasing of the rows up to sqrt(N), the near-maximal phases of the
rows above sqrt(N) cannot be made disjoint on U. It is OPEN. Bounds row by row, (ii) and (ii'), are FALSE AS STATED
for every q; (ii') holds at q = 29 and gives T3 there by count.

The twin line stands at FW(q). OPEN.

## 7. Next test

(J), pre-register first. At q = 31, at each of the 24 phasings where (ii') fails:
- list, for each row above z, the phases whose hits on U are at least max - (S - |U|);
- decide whether some choice of them covers U.

S - |U| is 0 or 1, so a cover must use near-maximal phases with at most one overlap, and the search is small and
exact. If no choice covers U at any of the 24, then with the 11 phasings where (ii') holds this proves T3 at q = 31
in every class.

Statement for every q, to write from what (J) shows: two rows above sqrt(N) at near-maximal phases share a column of
U.

Pair walk: write what the turn symmetry of the real tuple (aligned columns in pairs ±n, c_p(-n) = -c_p(n) - 2 L_p)
forces on n*, before any computation.

## 8. Prior art

The turn n -> P - n and the counts prod (p - 1) and prod (p - 2) are the Chinese remainder theorem. The first aligned
column above home is the first twin pair above q, and n* <= L2(q) for every q is the twin form of Jacobsthal's question
at one tuple (session 72 line).
