# Session 64, line S: C1 in two teeth, grouped; the written proof at the real length L >= q

Date: 2026-11-29. Script `work/S/session64.py` (parts C1, CHAIN); results `s64_c1_250.json`,
`s64_chain_19.json`, `s64_chain_23.json`, `s64_chain_29_0.json`, `s64_chain_29_1234.json`; kernel
`C:/dev/primes/proofs/LineSK26Real.lean`; audit `work/S/session64_axioms.txt`.

## 0. The owner's check of session 63 and the direction

Owner's check: 0 differences. LineSK25Order rebuilt alone from proofs/ with one thread in 28 s, 0 errors;
LineSAxioms 364 `#print` lines against 364 theorem declarations in 27 files, 0 sorryAx, 349 on the three axioms.

Direction. "T3h in the greedy order" is recorded as computed (the greedy order is built from the conditional
misses that make up the covering); the work moves to L >= q, where the proof has to live. Part 1: C1 in two
teeth, grouped, or the exact goal. Part 2: the written proof of the class covering bound at one L with
q <= L <= W and P (1 - d)^L < 2, from the listed facts only, step by step, stopping at the first step that
does not go through.

The groupings of Part 1 were searched and the checks of Part 2 are the owner's checks of each step; the
predictions on record this session are the owner's (section 4). Every computed statement below is MEASURED on
its stated range, with its exception count.

## 1. Part 1: C1 in two teeth

Objects. Machine 5..q, two teeth. The row p leaves both columns 0 and j open at p - 4 + u_p(j) of its p phases,
u_p(j) = 2 [p | j] + [p | 3j - 1] + [p | 3j + 1] (the phases that strike both: the same class, or the two
classes h = 3^-1 apart). R_j = prod over the rows p of the factor p (p - 4 + u_p(j)) / (p - 2)^2 (corrected in
session 65: the factor carries the p; the gate S(5) = 0 needs it), S(L) = sum over
j = 1..L of (R_j - 1). Expanding the product over the sets g of rows:
S(L) d^2 = sum over g > 1 of (c_g / g)(W_g(L) - 4^omega(g) L / g), c_g = prod over the rows not in g of
(1 - 4/p), W_g(L) = sum over j <= L of prod over p in g of u_p(j). The goal of sessions 62 and 63:
S(L) <= 0 for L <= q <= 3L + 1. Gate: S(5) = 0 at the row 5, S(7) = 0 at the rows 5, 7 (session 52), the
largest S over the range is 0 (these two exact zeros).

### 1.1 Fixed groupings: FALSE AS STATED

The rows 5, 7 alone (q = 7) settle it. The three terms (c_g / g)(W_g(L) - 4^omega(g) L / g), g = 5, 7, 35,
exact fractions:

| L | g = 5 | g = 7 | g = 35 | sum |
|---|---|---|---|---|
| 5 | 0 | -6/245 | 1/49 | -1/245 |
| 7 | -9/175 | 0 | 9/175 | 0 |

At L = 7 the term of 35 is paid only by the term of 5; at L = 5 only by the term of 7. FALSE AS STATED: "there
is a partition of the terms into two or more groups, the same at every L, with every group <= 0": on the rows
5, 7 every such partition has a positive group at L = 5 or at L = 7 (both in the range L <= q <= 3L + 1). A
grouping that works has to depend on L. The three fixed groupings tried, each with its first positive group
(every L <= 250, every prime q in [L, 3L + 1], 10,812 cells):

| grouping | positive groups | largest, at (L, q) |
|---|---|---|
| by omega(g) (all g with k rows together) | k = 2: 11 cells; k = 3: 5 cells | 0.28 at (7, 7), k = 2 |
| by the smallest row of g | 574 cells | 0.111 at (5, 7), row 5 |
| by the largest row of the part of g on the rows <= L | 8,147 cells | 0.295 at (7, 11), row 7 |

### 1.2 The grouping by the rows above L

Split the rows at L: A = the rows p <= L, B = the rows L < p <= q (q <= 3L + 1). Group each g by its part g_B
on B. Summing over the part on A gives the factors of A back as a product, P_A(j) = prod over A of
(1 - 4/p + u_p(j)/p) and d_A^2:

  group g_B = 1: H_1 = c_B d_A^2 S_A(L), the machine of the rows <= L alone at the length L;
  the other groups together: H_rest = sum over j <= L of P_A(j)(P_B(j) - c_B) - L d_A^2 (d_B^2 - c_B),

with c_B = prod over B of (1 - 4/p), and S(L) d^2 = H_1 + H_rest. PROVED (kernel): `LineSK26Real.comb_split`,
the identity sum a_j b_j - L alpha beta = c (sum a_j - L alpha) + (sum a_j (b_j - c) - L alpha (beta - c)).

MEASURED, every L <= 250, every prime q in [L, 3L + 1], 10,812 cells: H_1 <= 0 and H_rest <= 0 at every cell, 0
exceptions. H_1 = 0 exactly at L = 5 and L = 7 (the exact zeros of the rows 5 and 5, 7); with A and B both
non-empty, the largest H_rest / d^2 is -0.00445 (L = 199, q = 211). Each group g_B alone, FALSE AS STATED: 677
cells of L <= 60 have a positive one (largest 0.0133 at L = 2, q = 7, g_B = 35).

Mechanism of H_rest <= 0. A row p of B divides 9j^2 - 1 for at most two columns j <= L, the j with
3j - 1 or 3j + 1 equal to p or 2p (the cofactor of a divisor above L of a number at most 3L + 1 is 1 or 2,
and 3 does not divide 3j +- 1). At such a column the offset 3j -+ 1 that p strikes carries no row of A (it is
p or 2p), so P_A(j) misses the factor 1 + 1/(p' - 4) from every row p' of A on that offset: on average over j
the factor of a row of A drops from (1 - 2/p')^2 to 1 - 4/p' + 3/p'^2. The columns that the rows above L favour
are the ones the rows below L disfavour. The count of these columns is at most the mean: |J_p| <= 4L/p (two
columns for p <= 3L/2, one above).

The exact goal left (OPEN), for every L and every prime q in [L, 3L + 1]:
(i) H_1 <= 0: S_A(L) <= 0 for the machine of the rows up to the largest prime q_A <= L, at the length L (M1 at
the pair (L, q_A), q_A <= L; at L = 77 this is the machine 5..73);
(ii) H_rest <= 0.
What (ii) needs beyond the count |J_p| <= 4L/p: the mean of P_A over the columns j with 3j +- 1 in {p, 2p},
p prime in (L, 3L + 1], at most d_A^2 times 4L / (p |J_p|) on the average over p. On the columns as a whole the
mean of P_A with one offset removed is d_A^2 prod (1 - 1/(p' - 2)^2) (0.83 over the rows 5 up); a proof needs
the primes of (L, 3L + 1] spread over the classes modulo the rows of A. Prior art: Brun–Titchmarsh in the form
of Montgomery and Vaughan (1973) bounds them by twice the mean, a factor 2 against the room of about
(1/0.83)(4/3) = 1.6.

In the kernel this session: `comb_split`.

## 2. Part 2: the written proof at the real length

Target T(L): at one L with q <= L <= W and P (1 - d)^L < 2, for each class a = 0..4 of the row 5, the
covering c_a(L) of its fixed columns c_1 < .. < c_C (C = C_a(L), the columns of 1..L the row 5 leaves open)
by the free rows 7..q is at most (1 - delta)^C, delta = prod over the free rows of (1 - 2/p).

Notation along a chain of the fixed columns: E = the columns before c_k; alive = the phase tuples of the free
rows that strike every column of E; mu_k = the share of the alive tuples that leave c_k open; mu^U_k = the mean
over the alive tuples of the product of the chain levels of K20 (a row with a phase on E and the class of c_k
new: 1; a row with no phase on E and the class new: max(0, 1 - 2/(p - m_p)), m_p = its phases on E; a row with
the class of c_k among the classes of E: 1 - 2/p). A link of c_k: a free row with a phase on c_k and on a column
of E (c_k - x = 0 or +-h_p mod p). Checks on 5..19, 5..23, 5..29, every class, every L from q to the factor-2 L
(51, 70, 91), every phase tuple of the free rows enumerated.

Step 1. FW(q) follows from T(L). PROVED (kernel): `FW_iff_classes_two`, `FW_two`. At P (1 - d)^L < 2, T(L) is
N(L) = 0, every class empty at L.

Step 2. c_a(L) = prod over k of (1 - mu_k) along any order of the fixed columns. PROVED (kernel):
`chainProd_eq`, `chainProd_order` (every prefix with a start left; a prefix with none gives c_a = 0 and T for
that class). Check: the chain counts against a direct sieve of the period. The longest run of struck columns of
the machine is 24 (5..19) and 33 (5..23); the chain has the last class empty from L = 25 and 34. 0
differences. (5..29: 42 from the chain; the direct sieve of 5..29 is the next gate.)

Step 3. The rows above 3L + 1. At L >= q no free row reaches 3L + 2. PROVED (kernel): `no_rows_above`. So
`rest_nonneg` covers no row at the real length: every free row has p <= q <= L.

Step 4. At L >= p every phase of the row p strikes at least two columns of the window. PROVED (kernel):
`twin_two_strikes` (p prime, p >= 5): the column with p | 6(f + x) - 1 and the column with p | 6(f + x) + 1,
both below p, are distinct since p does not divide 2. Check: the least count over all phases is 2 on the three
machines. On the fixed columns of a class, FALSE AS STATED: "at L >= p every phase of the row p strikes at
least two fixed columns of every class". Instance: 5..23, L = 23, class 2, the row 13 at the phase 0 strikes
the window at 9, 13, 22, of which only 13 is a fixed column (9 and 22 are struck by the row 5). The pairs
(row, L) with a phase on fewer than two fixed columns of some class: 46, 75, 83 on 5..19, 5..23, 5..29 (the
rows with L < 5p).

Step 5. mu^U_k >= delta at every column (R_k + U_k <= 0). PROVED (kernel): `muU_twin`. Check: the least
mu^U_k - delta is 0 (to 10^-16; equality at the first column of every class).

Step 6. A column with no link has mu_k >= delta. PROVED (kernel): `no_link_no_drop`. Check: at every link-free
column mu_k = mu^U_k (the link term is 0) and mu_k >= delta. Reach at the real length: in the left-to-right
chain only the first 1 or 2 columns of a class are link-free, on all three machines; every later column has a
link.

Step 7. The first step that does not go through (OPEN). At a linked column mu_k can fall below mu^U_k and below
delta. With
  G(L) = sum over the columns c_k <= L of ln((1 - delta)/(1 - mu^U_k)) (>= 0 by step 5),
  Lambda(L) = sum over the columns c_k <= L of ln((1 - mu_k)/(1 - mu^U_k)) (0 at the link-free columns by step 6),
ln c_a(L) - C ln(1 - delta) = Lambda(L) - G(L), so the exact inequality left is, at one L with q <= L <= W and
P (1 - d)^L < 2, for each of the five classes:

  Lambda(L) <= G(L).

What the kernel gives on the two sides: G >= 0 (step 5, with equality allowed at every column: the Harris step
gives mu^U_k >= delta) and Lambda_k = 0 at the link-free columns (step 6). Step 7 needs a positive lower bound on
G and an upper bound on the loss ln((1 - mu_k)/(1 - mu^U_k)) at a linked column. Steps 3 and 4 are the facts
with L >= q in them: step 3 empties the rest of the split, and steps 5 and 6 hold at every L; so L >= q enters
at step 7.

Checks of step 7, at L = q, per class: G, the losses (the positive terms of Lambda), the link gains (the
negative terms), D = Lambda - G; the column where the class dies (mu_k = 1) and mu^U_k there.

| machine | delta | class | C(q) | G | losses | link gains | D | dies at | mu^U there |
|---|---|---|---|---|---|---|---|---|---|
| 5..19 | 0.3904 | 0 | 11 | 4.635 | 3.140 | -0.201 | -1.697 | 25 | 0.436 |
| | | 1 | 12 | 4.902 | 3.140 | -0.654 | -2.416 | 24 | 0.436 |
| | | 2 | 11 | 3.985 | 2.744 | -0.776 | -2.016 | 23 | 0.436 |
| | | 3 | 11 | 4.335 | 2.887 | -0.568 | -2.016 | 22 | 0.533 |
| | | 4 | 12 | 5.019 | 3.171 | -0.568 | -2.416 | 21 | 0.533 |
| 5..23 | 0.3565 | 0 | 14 | 4.562 | 3.030 | -0.817 | -2.349 | 33 | 0.452 |
| | | 1 | 14 | 4.562 | 3.030 | -0.817 | -2.349 | 32 | 0.452 |
| | | 2 | 14 | 4.375 | 3.002 | -1.153 | -2.525 | 33 | 0.398 |
| | | 3 | 13 | 4.479 | 2.591 | -0.773 | -2.661 | 34 | 0.461 |
| | | 4 | 14 | 4.657 | 2.905 | -0.773 | -2.525 | 33 | 0.461 |
| 5..29 | 0.3319 | 0 | 17 | 4.372 | 2.727 | -1.637 | -3.282 | 43 | 0.404 |
| | | 1 | 18 | 4.470 | 2.727 | -2.185 | -3.928 | 42 | 0.404 |
| | | 2 | 17 | 4.254 | 2.759 | -1.702 | -3.197 | 43 | 0.356 |
| | | 3 | 17 | 4.503 | 2.518 | -1.212 | -3.197 | 42 | 0.356 |
| | | 4 | 18 | 4.688 | 2.518 | -1.758 | -3.928 | 41 | 0.356 |

- Lambda <= G at every alive cell L >= q: 20, 50, 66 cells on the three machines, 0 exceptions; the largest D
  is -1.697, -2.349, -3.197 (the covering at most e^-1.7 of the independent one).
- The losses alone stay below G at every alive L >= q: the largest ratio losses / G is 0.784, 0.698, 0.649.
- Every class is empty well below the factor-2 L: from L = 21..25, 32..34, 41..43 against 51, 70, 91. So T(L)
  holds on the three machines at the factor-2 L by emptiness, with N(L) = 0 from L = 25, 34, 43.
- How the class dies. The last columns are linked by most rows (4 or 5 of the 6 free rows of 5..23 have the
  class of c_k already met), and there the exact miss rises above the chain level: at the death column
  mu_k = 1 while mu^U_k = 0.36 to 0.53. The last link terms are gains (mu_k > mu^U_k), down to -infinity at
  the death column. The end of the class is carried by the link term; G grows by 0.06 to 0.6 per column and
  stays finite.

Where the line stands on Part 2: steps 1 to 6 PROVED in the kernel; step 7 OPEN, the inequality
Lambda(L) <= G(L) above, MEASURED on 5..19 to 5..29 at every alive L >= q with 0 exceptions.

## 3. The kernel

New file `LineSK26Real.lean` (imports K1): 100 lines, 5 theorems, 28 s alone (with the olean written).

- `six_ne_zero`, `two_ne_zero_zmod`: 6 and 2 are not 0 modulo a prime p >= 5 (p >= 5 for 2).
- `twin_two_strikes`: step 4.
- `no_rows_above`: step 3.
- `comb_split`: the grouping identity of section 1.2.

Audit over 28 files: 369 `#print axioms` lines against 369 theorem declarations, 0 errors, 0 sorryAx; 354 on
propext, Classical.choice, Quot.sound; 7 on propext and Quot.sound; 8 on propext; the 5 new on the three
(`work/S/session64_axioms.txt`).

## 4. Scorecard

| statement | by | result |
|---|---|---|
| C1 not termwise (g = 35, L = 5) | owner | held; and every grouping fixed in L has a positive group (rows 5, 7 at L = 5, 7) |
| at L >= p every phase of the row p strikes the window at least twice | owner | PROVED (`twin_two_strikes`); FALSE AS STATED on the fixed columns of a class (5..23, L = 23, class 2, row 13) |
| the rows above 3L + 1 cover at most independently, at L >= q | owner (listed fact) | PROVED and empty there (`no_rows_above`) |
| the proof has to live at L >= q | owner | the steps with no L in them (5, 6) stop at the linked columns; step 7 is where L >= q acts |

## 5. The ledger of line S, sessions 50 to 64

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

FALSE AS STATED this session: every grouping of the C1 terms fixed in L (rows 5, 7, L = 5 and 7, exact); the
groupings by omega(g), by the smallest row, by the largest row of the part on the rows <= L, by each g_B alone
(instances in section 1); two strikes on the fixed columns of a class (5..23, L = 23, class 2, row 13, phase 0).

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57).

## 6. Where line S stands

PROVED in the kernel, added this session: two strikes per phase at L >= p (`twin_two_strikes`); no rows above
3L + 1 at L >= q (`no_rows_above`); the split of the comb sum (`comb_split`). 369 theorems in 28 files, axioms
propext, Classical.choice, Quot.sound or fewer.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN. In the written proof at the real
length, steps 1 to 6 are kernel theorems and the open step is step 7: at one L with q <= L <= W and
P (1 - d)^L < 2, on each of the five classes of the row 5, Lambda(L) <= G(L), the link term of the chain at most
the R + U gain. MEASURED on 5..19 to 5..29 at every alive L >= q with 0 exceptions; there the classes are empty
from L = 25, 34, 43, and the end of each class is carried by the link term at its last columns.

C1 in two teeth stands at the two groups of the split by the rows above L: H_1 <= 0 (M1 of the rows <= L at the
length L) and H_rest <= 0, for every L and every prime q in [L, 3L + 1]. OPEN; MEASURED to L = 250.

## 7. Next test

Pre-register on 5..19, 5..23, 5..29 at every alive L >= q, before the run: step 7 in two halves.
(7a) The loss at a linked column against what the rows on the linking phases take: with J_p the phases of p on
c_k and on a column of E, 1 - mu_k <= (1 - mu^U_k) + the share of the alive tuples with some row p on J_p (a
union bound over the rows, written and kernel-ready). Prediction: holds at every linked column; refuted by one
column above it.
(7b) The last columns of a class: the alive tuples before the death column and, for each, the rows that leave
c_k open; the statement to test is that at the death column every alive tuple has every free row on a phase
that strikes E (every row used up). Gate first: the direct sieve of 5..29 against the death at L = 43.
Kernel alongside: C1, the group H_rest, starting from the count |J_p| <= 4L/p of the columns a row above L
favours.
