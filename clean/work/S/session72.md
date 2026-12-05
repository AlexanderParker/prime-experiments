# Session 72: a written attempt at "a peak at e has e <= L2(q)", every q

Correction (session 74): FW at L2 is e <= L2 for every tuple (N(L2) = 0 with the kernel window Ico 0 L2, `FW_of_lt_two`; R(q) <= L2 - 1), so T3 is at N = L2. This file's earlier wording e < L2 and N = L2 - 1 is corrected below.

Line S, main line. No new enumeration.

## 0. Direction, and what the kernel already decides

By the owner's direction:
- Proof by exhaustion is banned. A count inside a general argument that holds for every q is allowed and wanted.
- The kernel takes only what the general argument uses.
- Computation is used only to check a step's statement at small q.

The target: in the class a of row 5, FW is exactly "no peak ends at a fixed column e > L2(q)" (`death_peak`,
`cstar_pinned`). Here L2(q) is the least L with P (1 - d)^L < 2, with P = prod over 5 <= p <= q of p and
d = prod over 5 <= p <= q of (1 - 2/p). Its values are 51, 70, 91, 115, 719, 18,049, 332,303 at q = 19, 23, 29,
31, 101, 1009, 10,007. L2(q) / (q ln^2 q) runs 0.28 to 0.40 (`work/S/session72.py`).

What the kernel laws decide before any computation:
- `peak_iff`, `peak_row_pinned`, `peak_card`, `no_descent` and `peak_local_max` are local. They speak of the pins,
  of the column e, and of one-row moves. None of them gives a count over the whole window E.
- `death_peak` and `exists_peak_above` reduce FW to the peaks; they do not bound e.
- So no kernel law decides step 3 below, and the kernel decides steps 1 and 2 once F1 and the identity are in it
  (done this session, section 2).
- The only computation run is arithmetic on q alone: s(q), L2(q), and the split of step 3c. No tuple is
  enumerated.

## 1. The construction

Setting.
- The class a fixes row 5; a column n is fixed when (n + a) mod 5 is not 1 or 4.
- The free rows are the primes 7 <= p <= q, m of them. Row p strikes x iff x = f_p or f_p + h_p (mod p), its two
  classes (`twin_hit_pins`).
- A peak at e strikes every fixed column of E = E_N, the fixed columns in [1, N] with N = e - 1.
- S_p is the number of columns of E struck by row p. mult(x) is the number of rows striking x. O is the sum over E
  of (mult(x) - 1).

### Step 1. The strike budget of a row. PROVED (`LineSK33Budget.block_three`, `fixed_ap_blocks`, `fixed_ap_le`)

Row p's strikes in one class in [1, N] are an arithmetic progression x0, x0 + p, x0 + 2p, ..., with
k <= ceil(N/p) terms.

Because p is coprime to 5, the residues mod 5 of five consecutive terms are five distinct residues, so exactly
three of them are fixed (`block_three`). Of k terms, at most 3 floor(k/5) + min(3, k mod 5) are fixed
(`fixed_ap_le`).

The rounding term min(3, r) - 3r/5 is at most 6/5 (at r = 3). So each class gives at most (3k + 6)/5 fixed
strikes, and

  S_p <= (6 ceil(N/p) + 12)/5 <= 6N/(5p) + 18/5.

The same lemma with difference 1 counts E itself: every five consecutive columns hold exactly three fixed ones, so
|E_N| >= 3 floor(N/5) >= (3N - 12)/5.

### Step 2. The identity. PROVED (`strike_identity`)

Every column of E is struck at a peak, so the sum of S_p over the rows equals |E| + O. Equivalently,
|E| = (sum of S_p) - (sum over D of (mult - 1)), where D is the set of columns struck by two or more rows.

Consequence of steps 1 and 2 alone, PROVED (written). Let s(q) be the sum over 7 <= p <= q of 2/p. Since O >= 0,
(3N - 12)/5 <= (6N/5)(s/2) + 18m/5, so

  if s(q) < 1, then N <= (4 + 6m) / (1 - s(q)).

This gives 218 at q = 19 (s = 0.844) and 582 at q = 23 (s = 0.931), against L2 = 51 and 70. There is no
ceiling from q = 29 on (s = 1.0002), and s(q) grows like 2 ln ln q.

So the bare count misses L2 at every q: where it gives a ceiling, the ceiling is above L2, because of the factor
1/(1 - s) and the rounding 18/5 per row. Every q needs step 3.

### Step 3. The overlap bound. OPEN, and it is the root question

The step needs a lower bound on O at a peak, for every q, at least Sum S_p - |E| + 1 when N = L2(q). Then no
tuple strikes all of E_{L2}, which is FW in the class a.

3a. What a peak adds, each fact read against "a lower bound on O growing with e":
- every row pinned (`peak_row_pinned`): a pin is a column with mult = 1, so pins add nothing to O. With at least m
  pins, D <= |E| - m.
- `peak_card` (m <= |E|) is a fact about the first m fixed columns; at N of order q ln^2 q it is empty.
- the one-class residues off e (`peak_iff`): a condition at the single column e.
- the near partition (MEASURED, session 71: D = 1 to 4 at c* on 5..19 to 5..29) says the overlaps at the top
  peaks are small, the opposite of what step 3 needs.
- The bound uses none of them. The peak facts are local, at e and at the pins; step 3 is a count over all of E.

3b. What is PROVED about overlaps for every q.
- Pair coincidences. Rows p and p' strike a common column in [1, N] exactly on the four classes mod p p' that
  combine one class of each (Chinese remainder). Each is a progression of difference p p', coprime to 5. By
  `fixed_ap_blocks` with that difference, each class holds at least 3 floor(floor(N/(p p'))/5) fixed
  coincidences.
- So a pair forces coincidences on E_N only when p p' <= N/5. When p p' > N none is forced (F3, the owner's check).
- Inclusion-exclusion: mult - 1 >= C(mult, 2) - C(mult, 3) for every mult >= 1. So O >= (pair coincidences in E)
  - (triple coincidences in E). PROVED (written).
- The triple coincidences are bounded above only up to a rounding term of 8 per triple, and there are of order
  m^3 triples. That rounding is where the count stops; this is Brun's truncation.

3c. Where the forced overlaps cannot come from (the split at z = sqrt(N), N = L2). The share of the count capacity
carried by the rows above z is s_big = the sum over sqrt(L2) < p <= q of 2/p.

| q | 19 | 23 | 29 | 101 | 1009 | 10,007 | 100,003 | 1,000,003 |
|---|---|---|---|---|---|---|---|---|
| s(q) | 0.844 | 0.931 | 1.000 | 1.559 | 2.332 | 2.900 | 3.344 | 3.708 |
| s_big | 0.559 | 0.646 | 0.715 | 0.628 | 0.668 | 0.736 | 0.791 | 0.839 |

- MEASURED (arithmetic on q only): s_big < 1 for these q.
- PROVED for large q (Mertens): ln L2 / ln q tends to 1, so s_big tends to 2 ln 2 = 1.386.
- From some q on, then, the rows above sqrt(N) carry by themselves a count capacity above |E|. No pair of them
  forces a coincidence (p p' > N), and every pairwise coincidence class can be phased out of E_N one pair at a
  time (F3).
- So for every q the overlaps that step 3 needs must come from three or more of these rows at once, or from their
  joint action with the open set of the rows below sqrt(N).

The exact statement left, for every prime q and every class a:

> T3. For every phase tuple of the rows 7 <= p <= q and N = L2(q): if every fixed column of [1, N] is struck,
> then the sum over E_N of (mult(x) - 1) is at least (sum over the rows of S_p) - |E_N| + 1.

T3 is a contradiction in its hypothesis, so it is FW in the class a restated: no tuple strikes every fixed column
below L2(q). It is the root question.

What a proof of it would need, written as the three parts it would take:
- (i) A lower bound, uniform over all phases, on the open set U_z of the rows up to z inside E_N.
- (ii) An upper bound, uniform over the phases, on the columns of U_z one row above z can strike.
- (iii) The two together must beat the capacity of the rows above z.
- The count form of (i) is the lower-bound sieve of dimension 2. It gives (i) only when ln N / ln z exceeds the
  sieving limit (about 4.27). There the rows above z carry a count share of about 2 ln(ln q / ln z), far above the
  share d_z f(ln N / ln z) that the rows below z leave open.
- So (ii) at the equidistributed rate does not close (iii). That route reaches ceilings of size q^c with c > 1, not
  L2 of size 0.4 q ln^2 q.
- A proof of T3 needs a construction-level fact about how three or more rows above sqrt(N), each a progression of
  its own difference, cannot jointly fill U_z, uniformly in the phases. This is the object the owner's F3 points
  at.

### Step 4. The ceiling, and its comparison with L2(q)

Not reached: it needs step 3. From steps 1 and 2 alone the ceiling exists only at q = 19 and 23 (218 and 582), and
it lies above L2 there.

## 2. Part 2, the kernel: `LineSK33Budget`

`C:/dev/primes/proofs/LineSK33Budget.lean` imports Mathlib only and holds 6 theorems and 1 definition (`Fixed5`). It
compiled alone with one thread in 29 s, with 0 errors and 0 warnings, after one iteration (`Finset.range_subset`
now takes a pointwise argument).

- `block_residue`: the 100 residue cases, by `decide`.
- `block_three` (F1): for p coprime to 5, five consecutive terms of a progression of difference p hold exactly
  three fixed columns.
- `fixed_ap_sum_block`, `fixed_ap_blocks`: of the first 5t terms exactly 3t are fixed.
- `fixed_ap_le`: of the first k terms at most 3 floor(k/5) + min(3, k mod 5) are fixed. This is step 1.
- `strike_identity`: when every column of E is struck, the strikes summed over the rows equal |E| plus the sum
  over E of (multiplicity - 1). This is step 2.

These are the steps of section 1 marked PROVED that the argument uses. The capacity ceiling, the
inclusion-exclusion inequality and the pair count of 3b stay written: they are direct from these lemmas and are not
used past the stop.

Audit (`work/S/session72_axioms.txt`; LineSAxioms regenerated with K33): 471 theorems in 36 files, 0 errors, 0
sorryAx. All 6 theorems of K33 depend on propext, Classical.choice and Quot.sound.

## 3. The ledger of line S, sessions 50 to 72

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

FALSE AS STATED this session: none.

## 4. Where line S stands

PROVED in the kernel, added this session:
- the strike budget of a row on the fixed columns (F1, exact, with its rounding term);
- the strike identity.

The kernel holds 471 theorems in 36 files, on the axioms propext, Classical.choice and Quot.sound or fewer.

The written argument "a peak at e has e <= L2(q)" for every q:
- steps 1 and 2 are PROVED (K33);
- step 3, the overlap bound, is OPEN and is the root question: T3 is FW in the class a restated;
- step 4 is not reached.

The bare count bounds e only for s(q) < 1 (q <= 23), and there above L2.

The forced overlaps needed for every q cannot come from any single pair, since the pairs with p p' > N force
none. For large q the rows above sqrt(L2) carry a count share tending to 2 ln 2 > 1, so the count does not exclude
that they alone strike all of E. The overlaps must come from three or more rows above sqrt(N) together, or from
those rows against the open set of the rows below sqrt(N).

The twin line stands at FW(q). OPEN.

## 5. Next test

Part (ii) of step 3, written first, with computation only to check its statement at q = 29 and 31. Take N =
L2(q), z = sqrt(N), and U_z the open set of the rows up to z in E_N. The phases of the rows up to z are
arbitrary.

The statement to write and test: "a row p above z strikes at most (2/p)|U_z| + 2 columns of U_z, for every phase
of p and every phasing of the rows up to z".

- If it holds for every q, then the count closes step 3 exactly when |U_z| (1 - s_big) exceeds twice the number of
  rows above z.
- If it fails, the failure shows how a row above z can concentrate on the open set of the rows below. That is the
  joint structure T3 must exclude.

Pre-register the statement, the prediction and the refuting instance before the check.

## 6. Prior art

Prior art (checked 2026-11-30):
- The longest run of struck columns is a twin form of Jacobsthal's function.
- For one residue class per prime, the best upper bound is Iwaniec's j(P(y)) << y^2 (1978, linear sieve). The
  conjecture x (log x)^{2+o(1)} (Maier and Pomerance) is open.
- For two residue classes per prime this check found lower bounds only: Ford, Konyagin, Maynard, Pomerance and
  Tao, "Long gaps in sieved sets" (JEMS 2021), and a conjectured paired bound (arXiv 1706.00317).
- No known upper bound reaches L2(q), about 0.4 q ln^2 q (the conjectured scale). So Part 1 is not a
  re-derivation.
