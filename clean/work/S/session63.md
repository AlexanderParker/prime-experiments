# Session 63, line S: a test family with negative prefixes; T3h-W and the column order; H1 in the kernel

Date: 2026-11-29.

## 0. The owner's check of session 62 and the owner's notes

0 differences. LineSK24Link rebuilt alone with one thread in 29 s, 0 errors; LineSAxioms 360 `#print axioms`
lines against 360 theorem declarations in 26 files, 0 sorryAx, 345 on the three axioms (all 7 new); no sorry,
admit, axiom, native_decide or extern. Statements read: `no_link_no_drop`, `t3h_prefix`, `Nwin_anti`,
`FW_of_lt_two`, `FW_two`, `lt_two_of_rate`, `FW_iff_classes_two`. Recomputed: the least L with P (1 - d)^L < 1
against < 2 is 54 / 51, 73 / 70, 94 / 91; up to q = 131 the gain is 3 to 7 columns for q >= 19 (6 at q = 131).

- (H1) The class covering at L, P(c_1 .. c_C struck), does not depend on the order in which the chain takes the
  columns; only the prefixes do. T3h-W (payments both ways inside the window) is the same as T3h for some order
  of the columns of the window. The session 57 refutation touches only the left-to-right prefixes.
- (H2) Candidate for where L >= q enters (owner's working, not checked): at L >= p every phase of the row p
  strikes at least two columns of the window (6n = +-1 mod p has two residues), so no free row is spare; below
  q some rows strike once or not at all.

## 1. Pre-registration (written before any run)

(a) The family. Twin machines with the rows {5} ∪ F, F a set of primes from 7 to 53 (any set, not an initial
segment: rows removed or added), the window 1..L, the five classes of the row 5 (the phase a of the row 5; the
fixed columns c_1 < c_2 < .. the columns 1..L the row 5 leaves open at a), the free rows F at every phase tuple,
delta = prod_F (1 - 2/p). The prefix slack in the left-to-right order, s_a(L) = C_a(L) ln(1 - delta) -
ln P(c_1 .. c_C struck); a negative prefix is an L with s_a(L) < 0 (D_f > 0 at the window 1..L). Search: every
F with prod F <= 2 * 10^5, every class, every L with a start left. The family is the sets F with a negative
prefix; the test sets are the smallest few of them by prod F plus the ones with the deepest negative prefix,
each enumerated exactly (prod F tuples).
Why it should give negative prefixes: a drop needs a link (`no_link_no_drop`), and the gains come from the rows
used up. With few free rows, rows whose link distance (h_p or p - h_p) matches the spacing of the fixed columns
of the row 5 (5 for the row 7, 10 for the rows 29 and 31) make drops, and few rows are there to be used up and
pay for them. Large rows (p > L) strike the window once or not at all at many phases: they pay nothing.

(b) On the family, at every L with a start left: the covering against the independent one (s_a(L)); forward
T3h (the left-to-right chain, the flow of session 62); T3h-W (the left-to-right chain, payments both ways inside
the window along the links); the best order: an order of the C columns with every prefix slack >= 0, by exact
search over the subsets of the columns (s(S) depends only on the set S, by H1), and the fixed order rules
right-to-left, from both ends alternately, centre out, and the greedy rule (next the column with the largest
conditional miss). Since s(S) depends only on S, an order with every prefix >= 0 exists iff a chain of subsets
from the empty set to the window has s >= 0 at every step.
(c) H2: at each negative prefix, the rows p > L (rows with phases that strike the window once or not at all,
counted by phase).

Predictions (mine).
- The family is not empty: some F with prod F <= 2 * 10^5 has a negative prefix; every negative prefix has L < max F
  (some free row p > L is spare: H2).
- At every negative prefix with s_a(L) >= 0 at the full window (C columns, any order) an order exists; a
  negative full slack s_a(L) < 0 has no order (the last set is the window itself).
- T3h-W holds exactly where s_a(L) >= 0; forward T3h fails at every negative prefix (by `t3h_prefix`).
- No fixed rule (right-to-left, both ends, centre out) works at every cell; the greedy rule works wherever an
  order exists.
Refuted by: an empty family; a negative prefix with every free row p <= L; an order failing to exist with
s_a(L) >= 0; T3h-W failing with s_a(L) >= 0; greedy failing where an order exists.
Owner's (H1, H2): T3h-W is T3h in some order; the exceptions sit where some row is spare (p > L).

Scorecard (filled in section 4).

## 2. Part 1 (a): the family

Script `work/S/session63.py` (parts SEARCH, STUDY, AGG), results `work/S/s63_search.json`,
`s63_study_<F>.json`, `s63_agg.json`. Every phase tuple of the free rows enumerated exactly.

Search: 587 sets F of primes 7..53 with prod F <= 2 * 10^5; 14,900 windows with a start left (class, L). A
negative window (s_a(L) < 0, the covering of the window above the independent one): 677 windows in 225 sets.

| | sets | sets with a negative window |
|---|---|---|
| F containing the row 7 | 225 | 225 |
| F without the row 7 | 362 | 0 |
| |F| = 1, 2, 3, 4 | 13, 78, 286, 210 | 1, 12, 66, 146 |

The negative windows sit at L = 3 (450), L = 4 (225) and L = 15 (2). At L = 3 and 4 they are the classes 2, 3,
4 of the row 5, whose first two fixed columns are 2 apart (1, 3; 2, 4; 1, 3). Mechanism: the row 7 is the only
free row with the link distance 2 (h_7 = 5, 7 - h_7 = 2): one phase of the row 7 strikes both columns, so the
pair is struck together more often than independently. With the row 7 alone (F = {7}) the pair is struck at
1/7 against (1 - delta)^2 = (2/7)^2 = 4/49: s = ln(4/7) = -0.5596. Each further row brings the window back
toward the independent covering: -0.1204 (7, 11), -0.0278 (7, 11, 13), -0.0067 (7, 11, 13, 17); the full machine
5..19 has none (session 61). The two windows at L = 15: F = {7, 11, 17} and {7, 11, 19}, class 2, s = -0.0409
and -0.0651, the free rows 7 and 11 below 15 and the row 17 or 19 above it.

The test family: F = {7}, {7, 11}, {7, 13}, {7, 53}, {7, 11, 13}, {7, 11, 19}, {7, 13, 17, 19} (the row 11
removed), {7, 11, 13, 17}, {7, 11, 13, 19} (the row 17 removed), {7, 11, 13, 17, 23} (the row 19 removed),
{7, 11, 13, 17, 29} (the rows 19, 23 removed); sizes 7 to 527,527 phase tuples. Every cell below is a window
with a start left whose left-to-right chain has a negative prefix.

## 3. Part 1 (b), (c): the order of the columns

| F | cells | window < 0 | window >= 0 | an order exists | greedy | right-left | both ends | centre out | forward T3h | T3h-W | T3h in the greedy order |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 3 | 3 | 0 | | | | | | | | |
| 7, 11 | 6 | 3 | 3 | 3 | 3 | 2 | 3 | 2 | 0 | 1 | 3 |
| 7, 13 | 6 | 3 | 3 | 3 | 3 | 2 | 3 | 2 | 0 | 1 | 3 |
| 7, 53 | 6 | 3 | 3 | 3 | 3 | 2 | 3 | 2 | 0 | 1 | 3 |
| 7, 11, 13 | 13 | 3 | 10 | 10 | 10 | 3 | 3 | 6 | 0 | 4 | 10 |
| 7, 11, 19 | 22 | 4 | 18 | 18 | 18 | 6 | 5 | 6 | 0 | 12 | 18 |
| 7, 13, 17, 19 | 25 | 3 | 22 | 22 | 22 | 9 | 7 | 8 | 0 | 16 | 22 |
| 7, 11, 13, 17 | 25 | 3 | 22 | 22 | 22 | 9 | 11 | 8 | 0 | 16 | 22 |
| 7, 11, 13, 19 | 25 | 3 | 22 | 22 | 22 | 9 | 10 | 8 | 0 | 16 | 22 |
| 7, 11, 13, 17, 23 | 39 | 3 | 36 | 36 | 36 | 12 | 21 | 12 | 0 | 30 | 36 |
| 7, 11, 13, 17, 29 | 40 | 3 | 37 | 37 | 37 | 12 | 22 | 12 | 0 | 31 | 37 |
| all | 210 | 34 | 176 | 176 | 176 | 66 | 88 | 66 | 0 | 128 | 176 |

- A window with s_a(L) < 0 has no order (its last set is the window): 34 cells, the negative windows themselves.
- An order with every prefix slack >= 0 exists at every window with s_a(L) >= 0: 176 of 176 (exact search over
  the subsets of the window, C <= 18 at every cell; s(S) depends only on the set S). MEASURED on the family: an
  order exists iff the window itself is not negative.
- The order rule. The greedy rule (next the column with the largest conditional miss given the columns taken)
  works at 176 of 176. The fixed rules do not: right to left 66, from both ends 88, centre out 66 of 176. FALSE
  AS STATED: "right to left (from both ends, centre out) keeps every prefix >= 0". Instance for all three:
  F = {7, 11, 13}, class 3, L = 9 (columns 2, 4, 5, 7, 9): every fixed rule fails, the greedy order works; class
  2, L = 10: right to left and both ends fail, centre out works.
- Forward T3h: 0 of 176 (every cell has a negative left-to-right prefix, so `t3h_prefix` excludes a forward plan).
- T3h-W (the left-to-right increments, payments both ways along the links): 128 of 176. FALSE AS STATED: "T3h-W
  is T3h for some order of the columns" (H1, second part). Instance: F = {7, 11, 13}, class 3, L = 5, columns 2,
  4, 5, s = 0.5314. Left to right the drop at the column 4 (-0.0278) is linked only to the column 2 (the row 7
  at distance 2), whose gain is 0 (the first column), and the column 5 is not linked to the column 4 (distance 1
  is no link of the rows 7, 11, 13): T3h-W fails. In the order 2, 5, 4 every prefix is >= 0 and T3h holds. The
  48 cells are the classes 3 and 4 at L = 5, 7, 9 and 4, 6, 8 on every set (the same mechanism: a drop next to
  the first column, paid in no direction).
- T3h in the greedy order: 176 of 176. So on the family the statement that holds is: in the greedy order every
  prefix is >= 0 and every drop is paid once, forward, by the gains linked to it.

(c) H2. Every negative window in the search (677) has a free row p > L: at L = 3 and 4 every free row, at L = 15
the row 17 or 19 alone. 0 exceptions, but only 3 of the 14,900 windows with a start left have every free row
p <= L (the classes empty before L passes the largest free row): the test of H2 is weak on these sizes. At the
negative windows the rows p > L are spare in the sense of H2: a phase of p > L strikes the window at most twice
and at many phases once or not at all.

## 4. Part 2: the kernel

New file `LineSK25Order.lean` (imports K3): 63 lines, 4 theorems, 26 s alone. Audit over 27 files: 364 `#print
axioms` lines against 364 theorem declarations, 0 errors, 0 sorryAx; 349 on the three standard axioms, 7 on
propext and Quot.sound, 8 on propext; the 4 new on the three (`work/S/session63_axioms.txt`).

- H1, first part, PROVED (kernel): `chainProd_eq`: when every prefix is alive, the product of the chain factors
  c(P_(k+1))/c(P_k) along any order cs is c(cs.toFinset); `chainProd_order`: two orders of the same columns give
  the same product. With `c_empty` (c rs empty = 1, every row with a phase) and `telescope`. Hypotheses: Good rs,
  every prefix with a start left.
- C1 in two teeth: not reached in the kernel. The goal left is the one of session 62 (OPEN):
  sum over g > 1 of (c_g/g)(W_g(L) - 4^omega(g) L/g) <= 0 for L <= q <= 3L + 1; the termwise bound fails at g = 35,
  L = 5.

## 5. Scorecard

| prediction | by | result |
|---|---|---|
| the family is not empty; every negative window has a row p > L | mine | held (225 sets, 677 windows; every one with a row p > L) |
| an order exists wherever the window is >= 0 | mine | held (176 of 176) |
| T3h-W holds wherever the window is >= 0 | mine | refuted (128 of 176) |
| forward T3h fails at every cell | mine | held (0 of 176) |
| no fixed rule works everywhere; greedy works wherever an order exists | mine | held (66, 88, 66; greedy 176) |
| T3h-W is T3h for some order (H1) | owner | refuted as stated; T3h holds in the greedy order at 176 of 176 |
| the exceptions sit where some row is spare, p > L (H2) | owner | held (677 of 677), on a weak test (3 windows with every row p <= L) |
| the covering does not depend on the order (H1) | owner | PROVED (`chainProd_order`) |

## 6. The ledger of line S, sessions 50 to 63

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
| 63 | the greedy order keeps every prefix >= 0, and T3h holds in it | N | the test family, 176 of 176 |
| 63 | every negative window has a free row p > L (H2) | N | 677 of 677; 3 of 14,900 windows with every free row p <= L |

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57).

## 7. Where line S stands

PROVED in the kernel, added this session: the class covering does not depend on the order of the chain
(`chainProd_order`). 364 theorems in 27 files, axioms propext, Classical.choice, Quot.sound or fewer.
MEASURED: negative windows of a row-5 class need the row 7 (the only link distance 2); on the test family an
order with every prefix >= 0 exists exactly where the window is >= 0, the greedy order finds it (176 of 176), and
T3h holds in the greedy order (176 of 176). The greedy order is not drop-free: it drops at 120 of the 176 cells
(the drops paid forward by linked gains). FALSE AS STATED: T3h-W (left-to-right increments, payments both ways)
as the same thing as T3h in some order (48 cells); every fixed order rule.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2, equivalently every class of the row 5
empty there. OPEN. The open piece, in the form the family supports: at L >= q, on every class of the row 5, T3h
in the greedy order.

## 8. Next test

Pre-register on 5..19, 5..23, 5..29, the five classes of the row 5, every L from q to W (and below q): T3h in
the greedy order (an order and a forward plan of payments along the links), against the left-to-right T3h of
session 62; the rows behind the links in the greedy order. On a family that reaches L >= max F with a start left
(more free rows of small product, or the row 7 with rows removed above), H2 with a strong test: the windows with
every free row p <= L. Kernel alongside: C1 in two teeth, the comb sum on L <= q <= 3L + 1.
