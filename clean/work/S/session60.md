# Session 60, line S: the link of the integer check, the class reduction F3, the coefficient forms; every class of the low rows

Machine 5..q in two teeth unless said: the row p at the phase f strikes the column n iff p | 6(f + n) - 1 or
p | 6(f + n) + 1; d = prod over the rows of (1 - 2/p). The low rows are 5..y, the free rows y < p <= q;
delta = prod over the free rows of (1 - 2/p), d_low = prod over the low rows of (1 - 2/p), d = d_low delta.
A class f is a phase tuple of the low rows (the starts s = f_p mod p); C_f(L) its fixed columns on 1..L (the
columns no low row strikes at f); exact_f(L) = P(every fixed column struck by the free rows), every tuple of
the free rows; D_f = ln exact_f - C_f ln(1 - delta).

## 0. Owner's check of session 59 and owner's findings

0 differences (six files rebuilt one at a time, 247 #print lines against 247 theorem declarations, 0 sorryAx;
Part 2 recomputed by the first open column of each start). Conventions noted: the first-empty table is
floored at q; the counts of columns with mu_i < delta leave out the column where the class empties.

Owner's findings, put on the tree:
- (F1) `LineSK13Check` imports nothing; `os_2_3_5`, `os_2_7` prove that the Boolean `osUpTo` is true. The
  link to the machine (osAt ps L = true gives 0 <= Ex (ps.map toothRow) (gT L d k X) at every k, d = prod
  (1 - 1/p)) is not in the kernel; until it is, OS on 2..5 and 2..7 is a kernel evaluation with its meaning
  written only. (Item 1 below.)
- (F2) The classes of session 59 are the aligned ones. Every class of the low rows, L from q to W with a start
  left: 5..19 y = 5, 7, 11: 5, 35, 385 classes, 20, 39, 133 cells; 5..23 y = 5, 7: 50, 132 cells; 5..29
  y = 5, 7, 11: 66, 257, 1,053 cells. D > 0 at 0 of 1,750 cells; every class empty before W; least slack
  3.680 (5..19, aligned), 4.354 (5..23, aligned), 5.223 (5..29, row 5 at phase 2, L = 29): the aligned class
  is not always the least. Largest D -0.103 (5..19, y = 11, phases (2, 0, 6), L = 19, C = 4).
- (F3) The class average: N(L)/P = E_low[exact_f] and E_low[(1 - delta)^(C_f)] = E_low[(1 - delta)^(X_low)].
  So D_f <= 0 at every class, with GF of the low machine at the one tilt z = 1 - delta
  (1 - d_low + d_low (1 - delta) = 1 - d), gives the twin lemma at L. Consequence: if GF of the row 5 alone
  holds at every L, the session 57 instance (L = 10^9 + 1 < q) forces a class with D_f > 0 there, so
  "D_f <= 0 at every class" can hold only with L >= q (or L = W) used in its proof. (Item 2 below.)

## 1. Pre-registration of Part 2 (written before any run)

(a) GF of the low machine alone, two teeth.
- Statement: E_low z^(X_low) <= (1 - d_low + d_low z)^L, X_low the open columns of the low machine on a window
  of L columns, at z = 1 - delta of the machines 5..19, 5..23, 5..29, L = 1..200; low = the row 5 alone and
  the rows 5, 7. Exact (rational arithmetic over every phase tuple).
- Written proof for the row 5 alone, every L, every z >= 0 (before any run). The row 5 at the phase f strikes
  the columns with f + n = 1, 4 mod 5; along the window the pattern is O S O O S (open, struck) repeated. With
  L = 5m + r, X = 3m + c_f(r), c_f(r) the openings of the first r columns at the phase f. So
  E z^X = z^(3m) R_r(z), R_r(z) = (1/5) sum_f z^(c_f(r)): R_0 = 1, R_1 = (2 + 3z)/5, R_2 = (4z + z^2)/5,
  R_3 = (z + 4z^2)/5, R_4 = (3z^2 + 2z^3)/5. Two facts: z^3 <= ((2 + 3z)/5)^5 (weighted AM-GM, weights 2/5
  at 1 and 3/5 at z), and R_r(z) <= ((2 + 3z)/5)^r: 25 (((2 + 3z)/5)^2 - R_2) = 4 (1 - z)^2;
  125 (((2 + 3z)/5)^3 - R_3) = (1 - z)^2 (27 z + 8); 625 (((2 + 3z)/5)^4 - R_4) = (1 - z)^2 (81 z^2 + 128 z
  + 16); r = 0, 1 equality. So GF of the row 5 alone holds at every L and every z >= 0, with equality at L = 1
  and at z = 1. Kernel statement to build: `row_five_base`.
- Owner's prediction: the row 5 alone obeys GF at every L. Mine: the row 5 alone at every L (by the proof
  above); the rows 5, 7 at every L <= 200 at the three tilts and at every z of the grid 0, 0.01, .., 1;
  slack ln((1 - d_low + d_low z)^L) - ln E z^X equal to 0 at L = 1 and growing about linearly in L.
- Refuted by: an L with E z^X > (1 - d_low + d_low z)^L. Child if refuted for 5, 7: the L and the phases
  that raise E z^X.

(b) The per-column split and the R1 peel on every class of y = 5, 7 on 5..19, 5..23, 5..29.
- Per column i of a class (the chain of session 59: delta, then R, U, SFc, SFp to mu_i): (R_i + U_i <= 0) and
  (SFp_i <= -U_i), at every column with a start left before it.
- R1 peel: Delta(S) = c(S) c({y}) - c(S u {y}) with S = {c_1 .. c_(i-1)}, y = c_i, c over the free rows; by
  `LineSK9Pairs.R1`, with the rows taken in an order r_1, r_2, .., Delta = sum_j A_j, A_j the row term of r_j
  (its own term d' ((t/n) c(S') - (1/n) sum over its phases on y of c'(S' minus B_f)), averaged over the
  phases of r_1 .. r_(j-1) off y, S' the columns they leave). Orders: top first and bottom first.
- Consequence fixed before the run (PROVED from R1 and Delta_empty = 0): Delta_i = sum_j A_j and
  Delta_i >= 0 iff mu_i >= delta (Delta_i = c(S) (mu_i - delta)); at a column with mu_i < delta every order has
  a negative row term. So "one order with every row term >= 0" can hold only at the columns with
  mu_i >= delta.
- Mine: (R_i + U_i <= 0) at every column i >= 2 (equality at i = 1), 0 exceptions; (SFp_i <= -U_i) at every
  column, 0 exceptions; top first: every row term >= 0 at least at 90 % of the columns with mu_i >= delta.
- Refuted by: a column with R_i + U_i > 0, a column with SFp_i > -U_i. Child: the class, the column and its
  history (which rows are used up, which classes they cover).

(c) With F3.
- Per L from q to W: the largest D_f over the classes (y = 5, 7; and the least); the class average
  E_f[exact_f] = N(L)/P against E_f[(1 - delta)^(C_f)] = E_low[(1 - delta)^(X_low)]; the slack of the F3 bound,
  L ln(1 - d) - ln E_low[(1 - delta)^(X_low)].
- Also, the consequence of F3 on these machines: the lengths L <= W at which N(L) > P (1 - d)^L (direct count
  over the period, the struck runs), and at those L the classes with D_f > 0.
- Owner's numbers (F2) on the scorecard: D > 0 at 0 of 1,750 cells. Mine: max_f D_f < 0 at every L from q to
  W with a start left (0 exceptions); F3 slack > 0 at every L (follows from (a) at the tilt); N(L) > P (1 - d)^L
  only at L < q, and at each such L at least one class of y = 5 with D_f > 0 (forced by F3 and (a)).
- Refuted by: a cell with D_f > 0 at L >= q; an F3 slack < 0; N(L) > P (1 - d)^L at some L >= q.

## 2. Part 1: the kernel

Five new files in `C:/dev/primes/proofs`, each compiled alone from that directory with one thread, one lean
process at a time, each written as an olean with `lean -o` for the audit. Audit `LineSAxioms.lean`
(regenerated over the twenty files, one `#print axioms` per theorem; output `session60_axioms.txt`): 309
theorems, 0 errors, 0 with sorryAx; 295 on propext, Classical.choice, Quot.sound; 6 on propext, Quot.sound;
8 on propext. Of the 62 new theorems: 57 on the three, 5 on propext (`foldl_mul_eq`, `cntW_succ`, `cntW_le`,
`bump_length`, `replicate_getD`: list facts). No sorry, admit, axiom, native_decide or extern in the files.

| file | lines | theorems | compile alone | imports | contents |
|---|---|---|---|---|---|
| LineSK14Link | 232 | 16 | 32 s | K7EasyRow, K13Check | the link of the integer check: `osAt ps L = true` gives OS on the machine; OS on 2..5 and 2..7 restated on the machine |
| LineSK15Classes | 243 | 18 | 32 s | K4ThmFZ, K7Identities | the class average and the reduction F3 (any rows, one period, two teeth); E z^X as G(z); the row 5 alone obeys GF at every L and z >= 0 |
| LineSK16Coeff | 233 | 16 | 37 s | K11Gate | the coefficient forms: one period further (T and D), independent strikes (OS and DK) by the identity theorem for polynomials |
| LineSK17RunE | 142 | 4 | 27 s | K9Pairs | the sharp no-share lemma in two teeth (p > 3L + 1 on distances <= L), its exactness, E in run form (both teeth) |
| LineSK18PairSum | 140 | 8 | 27 s | K9Pairs | E C(X, 2) = sum over 1 <= j < L of (L - j) P(0, j open) |

### Item by item (statement, the hypotheses the kernel needed, where it stopped)

1. The link of F1. PROVED (kernel): `LineSK14Link.osAt_link`. Statement: ps positive and pairwise coprime;
   if `osAt ps L = true` then 0 <= Ex (ps.map toothRow) (gT L d k X) at every k, X the open columns of the window
   0 .. L - 1, d = prod (1 - 1/p). Mechanism of the proof: the period link turns Ex into the mean over the starts
   of one period; X at the start s is `cntW ps s L` (`X_tooth_eq`, by one column at a time); the histogram of
   `osAt` counts the starts by their openings (`histC_getD`, from `bump_getD` and `hist_fold`); the openings of a
   period are A = d P (period link with `share_tooth`), so P^2 Ex = A s1 - (P - A) s2, the integer `osAt` checks
   at k <= L; at k > L every term is 0. Hypotheses the kernel needed: the moduli positive and pairwise coprime;
   d is derived as A/P, not assumed. Restated on the machine: `os_2_3_5_machine` (2..5, every L <= 30),
   `os_2_7_machine` (2..7, every L <= 58), from `os_2_3_5`, `os_2_7`. F1 is closed: OS on 2..5 and 2..7 is a
   kernel theorem about the machine.
2. The reduction of F3. PROVED (kernel), `LineSK15Classes`.
   - `class_average`: P(X = 0) on low ++ free is the mean over the classes f of `exactC` (the mean over the free
     rows of the indicator that every column is struck). No hypothesis (it is `Ex_append`).
   - `exactC_eq_c`: exactC = c free (openSet low f V), the probability that the free rows strike the fixed
     columns of the class; needs only that f is a phase vector of the low rows. So E_low[(1 - delta)^(C_f)] is
     E_low[(1 - delta)^(X_low)] by definition: C_f is X_low at f.
   - `Ex_pow_X`: E z^X = G(z) of the law of X on 0..L, for |V| <= L.
   - `F3_reduction`: any rows, any V: (c free (openSet low f V) <= (1 - delta)^(X low f V) at every class) and
     (E_low (1 - delta)^(X_low) <= (1 - d_low + d_low (1 - delta))^L) give P(X = 0) <= (1 - d_low delta)^L.
     No other hypothesis; 1 - d_low + d_low (1 - delta) = 1 - d_low delta is algebra.
   - `F3_period` (moduli positive, pairwise coprime): the same for N(V)/P. `F3_twin` (distinct primes):
     d = prod (1 - 2/p) splits as d_low delta (`dTw_append`), so N(V)/P <= (1 - d)^L.
   - `exists_class_above`: if N/P > (1 - d)^L and GF of the low machine holds at 1 - delta, some class has
     exactC > (1 - delta)^(X_low). With `row_five_base` this is the owner's consequence in the kernel: on a
     machine above the twin lemma at L, with low = the row 5, some class of the row 5 has D_f > 0 at L.
   - `row_five_base`: the row 5 alone in two teeth, E z^X <= (1 - 3/5 + (3/5) z)^L at every L and every z >= 0
     (window 0 .. L - 1; a start is a phase, so this covers every window). The counts are computed in the kernel:
     the row 5 at the phase f leaves the column i open iff (f + i) mod 5 is 0, 2 or 3 (`twin5_hit_iff`), so
     X = 3m + c_f(r) for L = 5m + r (`S5_add5`, `S5_mul`); z^3 <= ((2 + 3z)/5)^5 with the difference
     (1 - z)^2 (243 z^3 + 1296 z^2 + 304 z + 32)/3125 (`pow3_le`); the five remainders by their factorisations
     (`rem5_le`). The written proof of section 1 (a) is this.
3. The coefficient forms (session 59 item 6). PROVED (kernel), `LineSK16Coeff`.
   - One period further needs no identity theorem: the window L + P has A = d P openings more at every start,
     so the law of the longer window is a moved up by A (b_(j+A) = a_j, b_j = 0 below A). `period_Tk`:
     T_k(L + P) = T_(k-A)(L) + A (1 - d) a_(k-A) for k >= A, and T_k(L + P) = U_0(L) = 0 for k < A. Hypotheses:
     A = d P, A <= P, a supported on 0..L, the mean (used only below A). `period_OS`: OS at L gives OS at L + P
     (needs a >= 0 and d <= 1, for the term A (1 - d) a_(k-A)). `period_Dk`: D_k(L + P) = D_(k-A)(L), 0 below A;
     `period_DK`: DK kept.
   - Independent strikes by the identity theorem: `coeff_nonneg_of_tilt`: if (1 - z)^m sum c_k z^k =
     kappa (1 - z)^m sum e_k (theta + (1 - theta) z)^k at every real z, with e >= 0, kappa >= 0,
     0 <= theta <= 1, then every c_i >= 0. Proof: the two polynomials agree on the reals other than 1, an
     infinite set (`Polynomial.eq_of_infinite_eval_eq`); the coefficients of (theta + (1 - theta) X)^k are >= 0
     (closed under sums and products, `nonnegCoeff_*`). `indep_OS`: OS of a gives OS of the thinned law at the
     share d (1 - theta) (T_0 = 0 from the derived mean; T_k = 0 above L). `indep_DK`: DK of (a, b) gives DK of
     the thinned pair; hypotheses: those of `indep_D` (the share of the next column of both laws, the thinning
     of both generating functions).
4. The run form of E. PROVED (kernel), `LineSK17RunE`. `twin_one_each_sharp`: a prime row p >= 5 with
   p >= 3L + 2 (p > 3L + 1) has no phase on two columns at distance at most L (a phase on both gives p | delta,
   p | 3 delta + 1 or p | 3 delta - 1, and |3 delta +- 1| <= 3L + 1 < p). `sharp_example`: the bound is exact,
   the row 7 at the phase 6 strikes the columns 0 and 2 (L = 2, p = 3L + 1). Why session 59 met p >= 3L + 4:
   `LineSK3LemmaK.twin_one_each` asks p >= 3L' + 1 for a window of L' columns, whose distances are at most
   L' - 1 (it needs only p >= 3L' - 1); on L' = L + 1 columns that is 3L + 4. The excess was in the hypothesis of
   that lemma, not in the mechanism. `E_run_twin`: with up the rows above 3L + 1, the run S inside a .. a + L - 1
   and the next column a + L: d_up E_low[c_up(S') 1(low misses a + L)] <= P(S struck, a + L open); the
   hypothesis NoShare of `E_bound` is now derived. `E_run_tooth`: the same with up the rows p >= L + 1.
5. The machine identity. PROVED (kernel), `LineSK18PairSum`. `choose_two_step`: C(X_(L+1), 2) = C(X_L, 2) plus
   the open columns before L when L is open; `choose_two_pairs`: E C(X_L, 2) = sum over y < L, x < y of
   P(x, y open), any rows; `choose_two_mean`: a pair law that depends only on the distance gives
   E C(X, 2) = sum over 1 <= j < L of (L - j) R(j); `choose_two_tooth`: on the one-tooth machine (rows p > 0,
   primality not used) E C(X, 2) = sum (L - j) P(0, j open). This is the identity PAIR(1) carried as a
   hypothesis in session 52.
6. The written-only entries N(L) even, the closed form of Delta_2, the step of rho, C1 in two teeth: not reached
   this session.

Every item 1 to 5 went through to the statement named.

## 3. Part 2: every class of the low rows

### (a) GF of the low machine alone

Exact rational arithmetic over every phase tuple, window 1..L, L = 1..200.

| low | tilt z = 1 - delta of | z | exceptions | slack at L = 2, 5, 10, 50, 200 |
|---|---|---|---|---|
| 5 | 5..19 | 0.609601 | 0 | 0.0425, 0.1504, 0.3008, 1.5042, 6.0169 |
| 5 | 5..23 | 0.643549 | 0 | 0.0334, 0.1191, 0.2382, 1.1910, 4.7641 |
| 5 | 5..29 | 0.668132 | 0 | 0.0279, 0.0996, 0.1992, 0.9958, 3.9833 |
| 5, 7 | 5..19 | 0.453441 | 0 | 0.0512, 0.2131, 0.3442, 3.0981, 14.0362 |
| 5, 7 | 5..23 | 0.500968 | 0 | 0.0403, 0.1654, 0.2642, 2.3864, 10.8275 |
| 5, 7 | 5..29 | 0.535384 | 0 | 0.0335, 0.1366, 0.2166, 1.9601, 8.9015 |

On the grid z = 0, 0.01, .., 1: 0 exceptions for the row 5 and for the rows 5, 7 at every L <= 200; the least
slack at L >= 2 and z < 1 is 1.6 * 10^-5 (row 5) and 1.0 * 10^-5 (rows 5, 7), at z = 0.99, L = 2: the two sides
touch to second order at z = 1. Slack 0 at L = 1 (one column: E z^X = 1 - d + d z). Mechanism: per period of
the row 5 the slack grows by 5 ln((2 + 3z)/5) - 3 ln z (0.1504 at the tilt of 5..19), so it is exactly linear on
L = 0 mod 5 (6.0169 = 40 * 0.1504). PROVED for the row 5 at every L and z >= 0: `row_five_base`.

### (b) The per-column split and the R1 peel, every class of y = 5, 7

| machine, y | classes | columns with a start left | mu_i < delta | chain miss reaches 1 | R_i + U_i > 0 | SFp_i > -U_i |
|---|---|---|---|---|---|---|
| 5..19, 5 | 5 | 70 | 16 | 5 | 0 | 7 |
| 5..19, 7 | 35 | 266 | 13 | 62 | 0 | 13 |
| 5..23, 5 | 5 | 100 | 20 | 6 | 0 | 20 |
| 5..23, 7 | 35 | 405 | 33 | 53 | 0 | 20 |
| 5..29, 5 | 5 | 128 | 21 | 7 | 0 | 36 |
| 5..29, 7 | 35 | 567 | 52 | 55 | 0 | 54 |

(The columns counted include the column where the class empties. At the columns where a chain miss reaches 1,
R_i + U_i is finite and counted; SFp_i is not finite and is left out of its count.)
- R_i + U_i <= 0 (equivalently mu^(U)_i >= delta: after the raised shares and the certain misses of the used-up
  rows, the conditional miss is at least the independent one): MEASURED, 1,536 columns of 120 classes, 0
  exceptions.
- SFp_i <= -U_i: FALSE AS STATED. Instance: 5..19, the row 5 at the phase 1, column 19 (i = 12), earlier fixed
  columns 1, 2, 4, 6, 7, 9, 11, 12, 14, 16, 17; the chain delta, R, U, SFc, SFp gives the misses 0.3904, 0.3904,
  0.5333, 0.8750, 0.7031: U = -0.267, SFp = +0.865. 150 exceptions in all. Mechanism: every exception sits where
  the shared-class step SFc has driven the miss to 0.78 to 0.98 (rows whose class of c_i is among the earlier
  ones and that missed it are certain misses); the phases striking two classes then bring it down, and SFp is
  large because it starts from a miss near 1. The exceptions sit at the late columns of a class (5..29, y = 5:
  i = 11 to 23; y = 7: i = 6 to 16).
- The R1 peel. The row terms A_j (top first and bottom first) sum to Delta_i at every prefix: the largest
  |Delta - sum A_j| / c(S) is 2.5 * 10^-16 (the kernel identity `R1`, checked numerically).

| machine, y | prefixes | Delta >= 0 | every row term >= 0, top first | bottom first |
|---|---|---|---|---|
| 5..19, 5 | 70 | 54 | 30 | 32 |
| 5..19, 7 | 266 | 253 | 193 | 195 |
| 5..23, 5 | 100 | 80 | 37 | 35 |
| 5..23, 7 | 405 | 372 | 242 | 233 |
| 5..29, 5 (class 0) | 23 / 26 | 20 / 22 | 7 | 9 |
| 5..29, 7 | 567 | 515 | 267 | 271 |

  (5..29, y = 5: the class of the row 5 at the phase 0 only; top first stopped at the prefix 23 at 3 * 10^6
  memo states.) Every order of the free rows on 5..19: y = 7, 24 orders: some order has every row term >= 0 at
  195 of the 253 prefixes with Delta >= 0, none at 58; no order works at every prefix; the best single order
  (11, 13, 17, 19) works at 195. y = 5, 120 orders: some order at 35 of 54, none at 19; the best (11, 7, 13, 17,
  19) at 34. FALSE AS STATED: "some order of the free rows has every row term >= 0 at every prefix with
  Delta >= 0". Instance: 5..19, the row 5 at the phase 0, prefix i = 5 (y = column 8); top first the terms over
  c(S) are -0.0073, -0.0079, +0.0370, +0.0535, +0.1200. At the columns with mu_i < delta every order has a
  negative term (Delta_i = c(S)(mu_i - delta) < 0).

### (c) With F3

Gate: the sum over the classes of the covering equals N(L) counted over the period by the struck runs, at every
L = 1..W, on the six (machine, y): 0 differences.

| machine | y | largest D_f at L >= q (L, class, C) | cells with D_f > 0, every L | least F3 slack at L >= q (L) | twin slack at L = q |
|---|---|---|---|---|---|
| 5..19 | 5 | -1.697 (19, phase 0, 11) | 0 | 0.543 (19) | 2.566 |
| 5..19 | 7 | -1.068 (19, (3, 1), 6) | 0 | 0.800 (19) | 2.566 |
| 5..23 | 5 | -2.349 (23, phase 1, 14) | 0 | 0.531 (23) | 3.023 |
| 5..23 | 7 | -1.211 (23, (1, 6), 8) | 0 | 0.928 (23) | 3.023 |
| 5..29 | 5 | -3.197 (29, phase 3, 17) | 0 | 0.559 (29) | 3.952 |
| 5..29 | 7 | -2.032 (29, (3, 5), 11) | 0 | 1.183 (29) | 3.952 |

- D_f <= 0 at every class and every L = 1..W with a start left, including L < q; D_f = 0 exactly where C_f <= 1.
- The F3 slack (L ln(1 - d) - ln E_low (1 - delta)^(X_low)) is positive at every L >= 2 and is the GF slack of the
  low machine at its tilt (for y = 5 it is the row 5 alone: 0.543 at L = 19 on 5..19). The class part carries
  the rest of the twin slack: at L = q, 2.566 - 0.543 = 2.02 (5..19), 3.023 - 0.531 = 2.49, 3.952 - 0.559 = 3.39.
- N(L) <= P (1 - d)^L at every L <= W on the three machines (runs count; first L with N(L) = 0: 25, 34, 43). The
  consequence of F3 has no instance here: on these machines no L is above the twin lemma. On a machine above the
  lemma at some L (the session 57 instance, L = 10^9 + 1 < q), `exists_class_above` with `row_five_base` gives a
  class of the row 5 with D_f > 0 there (PROVED, kernel).

### Scorecard

- Owner (a): the row 5 alone obeys GF at every L: held; PROVED (`row_five_base`).
- Mine (a): the row 5 at every L: held. The rows 5, 7 at every L <= 200 at the three tilts and on the grid: held
  (0 exceptions). Slack 0 at L = 1 and growing about linearly: held.
- Mine (b): R_i + U_i <= 0 at every column: held (1,536 columns, 0 exceptions). SFp_i <= -U_i at every column:
  refuted (150 exceptions). Top first with every row term >= 0 at 90 % of the columns with Delta >= 0: refuted
  (30/54, 193/253, 37/80, 242/372, 267/515: 52 % to 76 %).
- Owner (F2): D > 0 at 0 of 1,750 cells: consistent (0 of every cell here, every L). Mine (c): largest D_f < 0 at
  every L >= q: held. F3 slack > 0: held. N(L) > P (1 - d)^L only below q with a class D_f > 0 there: no L above
  the lemma on these machines, so no instance either way.

## 4. The ledger of line S, sessions 50 to 60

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
| 51 | the forms of the hazard; N(L) even | W | |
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
| 54 | the step of rho (band factor) | W | |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law | K; W | `I3`; `delta_chain`, `delta_step`; the closed form of Delta_2 W |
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
| 60 | R_i + U_i <= 0 at every column | N | 1,536 columns, 0 exceptions |

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard, N(L) even (51); the shortfall closed form, C1 in two teeth (52); the step of rho,
the closed form of Delta_2 (54); B4 of session 55 (the cut share); theorem B (56, 57). The coefficient forms and
the run form of E left the written list this session.

## 5. Where line S stands

PROVED in the kernel, added this session: the integer check of OS on 2..5 and 2..7 as a theorem about the
machine; the class average and the reduction F3 in two teeth; GF of the row 5 alone at every L and z >= 0; the
coefficient forms of one period (T, D) and of independent strikes (OS, DK); E in run form with the exact bound
p > 3L + 1; E C(X, 2) = sum (L - j) P(0, j open). 309 theorems in twenty files, axioms propext,
Classical.choice, Quot.sound or fewer.

With `F3_twin` and `row_five_base` (y = 5, z = 1 - delta >= 0), the twin lemma at L on 5..q reduces in the kernel
to one statement on the five classes of the row 5: c_free(fixed columns of the class) <= (1 - delta)^(C_f). At
L = W(q) this is FW(q). MEASURED on 5..19, 5..23, 5..29 at every L (0 exceptions); it cannot hold at every L on
every machine (the session 57 instance, by `exists_class_above`), so its proof uses L >= q or L = W.
The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently D_f(W) <= 0 for the five classes of the
row 5. OPEN.
MEASURED: R_i + U_i <= 0 at every column (1,536, 0 exceptions). FALSE AS STATED: SFp_i <= -U_i (5..19, phase 1,
column 19); some order of the R1 peel with every row term >= 0 (5..19, phase 0, prefix 5).

## 6. Next test

The kernel: the column chain as a Lean object on a class (the fixed columns, the miss mu^(U)_i after the raised
shares and the used-up rows), and R_i + U_i <= 0 (mu^(U)_i >= delta) as a theorem: per phase tuple the raised
factor 1 - 2/(p - m_p) against 1 - 2/p and the certain miss of a used-up row, averaged over the tuples alive.
Then N(L) even and the closed form of Delta_2. The open node: the shared-class part of the five classes of the
row 5 at L from q to W, summed over the run of fixed columns (SF summed against -(R + U) summed): pre-register
on 5..19 to 5..29 where the run sum turns negative and which pairs of classes h apart carry it.
