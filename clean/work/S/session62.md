# Session 62, line S: T3h on the five classes of the row 5; the factor 2 of N(L) even; C1 in two teeth

Date: 2026-11-29.

## 0. The owner's check of session 61

0 differences. The five files of session 61 rebuilt one at a time with one thread (LineSK19Compose 29 s,
LineSK20Chain 30 s, LineSK21Split 24 s, LineSK22Even 26 s, LineSK23DeltaRho 29 s): 0 errors. LineSAxioms 353
`#print axioms` lines against 353 theorem declarations in the 25 files, 0 sorryAx, 338 on the three axioms; no
sorry, admit, axiom, native_decide or extern. Statements read: `twin_from_row5`, `FW_iff_classes`, `muU_twin`,
`Nwin_twin_even`.

## 1. Pre-registration (written before any run)

Object. A class a < 5 of the row 5 on 5..q (q = 19, 23, 29), its fixed columns c_1 < c_2 < .. in the window
1..W (W = 57, 84, 135), the free rows 7..q, delta = prod (1 - 2/p). inc_i = ln(1 - delta) - ln(1 - mu_i),
mu_i the miss of c_i given c_1 .. c_(i-1) struck; s_f(i) = sum_(k <= i) inc_k (session 61). A gain is
g_j = inc_j > 0, a drop is n_i = -inc_i > 0. A link j -> i (j < i) of the row p: c_j = c_i, c_i + h_p or
c_i - h_p mod p (h_p = 3^-1 mod p): a shared class, or a phase of p striking both columns.

T3h (each gain paid once). The drops and gains of a class form a transport problem: a gain g_j pays at most g_j
in all, only to later drops linked to it by some free row; T3h holds at the class when every drop is paid in
full. Tested by the maximum flow (source -> gains with capacity g_j, gain j -> drop i on each link, drop i ->
sink with capacity n_i): T3h holds iff the flow equals the sum of the drops. Since a payment goes only from an
earlier column to a later one, T3h at W gives T3h on every prefix, so T3h on L from q to W is T3h at W; an
exception is reported with the first L at which the prefix fails. Beside it, T3h-greedy: the columns in order,
each drop drawing on its linked budgets oldest first (an allocation, not the best one).
Row by row: for every link used by the flow, the rows behind it (the rows p with c_j - c_i in {0, h_p, -h_p}
mod p); for each drop, whether the row 7 links alone pay it (the flow restricted to the row 7 links).

Predictions.
- Owner's (session 61, through the T1h count): every drop is covered by its linked gains.
- Mine: T3h holds with 0 exceptions on the 15 classes (5 per machine, 57 drops); T3h-greedy also holds; the row
  7 links alone pay 54 of the 57 drops in the flow as in the union count, and the other 3 are paid through the
  row 11 or the row 13 (the rows with h_p or p - h_p = 4: the distance 4 inside a period of the row 5); the
  share of the gains used is below one half on each machine.
- Refuted by: a class whose flow is short of its drops (reported with the class, the column, the first L, the
  mu chain, the linked gains and what they already paid); a drop not paid through the row 7, 11 or 13.
- Child if T3h fails: the exception's columns, and the pair term of the linking row at those columns
  (P(c_j and c_i struck) against (1 - delta)^2) to find what paid the drop in the actual covering.
- Child if T3h holds: the written proof in the shape of R + U <= 0 (one row at a time, the row's phases
  summed), with the step where L >= q enters (by `exists_class_above` some step must use it).

Scorecard (filled in section 5).

## 2. Part 1 (a): T3h on the five classes of the row 5

Script `work/S/session62.py` (part T3H; networkx maximum flow), results `work/S/s62_t3h.json`. The chains are
those of session 60, gated in session 61 against the runs count (0 differences).

| machine | drops | T3h exceptions (flow) | T3h-greedy exceptions | paid by the row 7 links alone | share of the finite gains used, per class |
|---|---|---|---|---|---|
| 5..19 | 16 | 0 | 0 | 15 | 0.243, 0.243, 0.299, 0.222, 0.222 |
| 5..23 | 20 | 0 | 0 | 19 | 0.072, 0.072, 0.083, 0.092, 0.092 |
| 5..29 | 21 | 0 | 0 | 20 | 0.080, 0.080, 0.090, 0.044, 0.044 |

T3h: MEASURED on 5..19, 5..23, 5..29, every L from 1 to W (so from q to W), 57 drops, 0 exceptions, in the
maximum flow and in the oldest-first allocation.

The rows behind the links (flow carried, summed over the classes; 7h = a phase of the row 7, 11h+13h = a link
that is a phase of the row 11 and of the row 13 at once):

| machine | 7h | 11h+13h | 29h |
|---|---|---|---|
| 5..19 | 3.3742 | 0.6732 | |
| 5..23 | 2.2212 | 0.8330 | |
| 5..29 | 1.8777 | 0.6680 | 0.8065 |

No flow runs through a shared class (a residue): every payment is a phase link. The row 7 (h = 5, 7 - h = 2)
carries the most. The three drops the row 7 does not pay are one drop per machine: the row 5 at the phase 2,
column 10 (i = 6), drop -0.1347, -0.1029, -0.0827. Its linked earlier columns are 3 (the row 7 class, the row 11
phase), 5 (the row 7 phase) and 6 (the row 11 phase and the row 13 phase, distance 4: h_11 = 4, 13 - h_13 = 4);
the gains there are 0.0012, 0.0566, 0.2829 on 5..19 (0.0036, 0.0435, 0.2097; 0.0043, 0.0356, 0.1672). The row
7 links (columns 3, 5) hold 0.0578, 0.0471, 0.0399, short of the drop; the column 6 pays it through the rows 11
and 13. On 5..29 the row 29 (h = 10, 29 - h = 19) carries a link of its own (0.8065).

Mechanism. A drop at c is made by a free row with a phase on c and on an earlier fixed column (a link): the
tuples alive favour the phases that struck the earlier column, and those phases now strike c. A gain at c_j is
made by the rows used up at c_j. The payment runs from c_j to c along the phase of the row that links them: the
row 7 at distance 5 along the period of the row 5, the rows 11 and 13 at distance 4, the row 29 at distance 10.

## 3. Part 1 (b): the proof in the shape of R + U <= 0, and where L >= q enters

Step 1, PROVED (kernel), `LineSK24Link.no_link_no_drop`: a drop needs a link. If no phase of any free row
strikes both c and a column of E (the earlier fixed columns), then
prod share(c) * P(E struck) <= P(c open and E struck), that is mu >= delta at c. Any rows, any phases, no
primality. The proof is the Harris step of `harris`, one row at a time, the row's phases summed, with the exact
miss [u misses c] in place of the chain miss: a phase that strikes c strikes no column of E (no link), so moving
the row from it to any other phase does not lower the indicator of alive, and Chebyshev's sum inequality on the
row applies. So the drops sit only at columns with a link, the measured T1h has its mechanism, and every drop
of the table above is at a linked column (as measured).

Step 2, the payment: a drop at c is at most the gains of the earlier columns linked to c, each gain paid once
(T3h). PROVED (kernel), `t3h_prefix`: such a plan gives s_f >= 0 at every prefix. This is where the proof stops.
A plan at W is a plan at every prefix (a payment runs only forward), so T3h at W on the five classes gives
D_f <= 0 at every L <= W, and by `twin_from_row5` the twin lemma at every L <= W. On the machines with
59.5 <= ln q <= 93.5 the twin lemma is false at L = 10^9 + 1 < q (session 57, `exceeds_of_Z_twin`, with the count
C and the product bounds as hypotheses), and `exists_class_above` with `row_five_base` gives a class of the row 5
with D_f > 0 there: that class has no T3h plan. T3h for every machine: FALSE AS STATED, with that instance
(KH + N, the hypotheses of `exceeds_of_Z_twin`). On 5..19 to 5..29 no prefix of any class is negative, so the
three machines here cannot show it.

Where L >= q enters. A row-by-row proof of step 2 that does not use L proves T3h on every machine and is
refuted. So the statement that can hold has payments that are not only forward: a drop at a column below some
L* may be paid by gains at later columns of the window, and the window must be long enough to hold them. The
exact goal left (OPEN): T3h-W at L >= q: on every class of the row 5, every drop at a column <= L is paid by the
gains at columns <= L linked to it (earlier or later), each gain once. At L >= q every free row p <= q <= L
completes a period inside the window, so every phase of every free row strikes the window; this is the
candidate for the step that uses L >= q (every class of a free row is met inside the window, so the gains of the
used-up rows at later columns exist for every link). Its test needs a machine with a negative prefix (a class
spending more early than it has built); none of 5..19 to 5..29 has one.

## 4. Part 2: the kernel

New file `LineSK24Link.lean` (imports K20, K22): 228 lines, 7 theorems, 27 s alone. Audit over 26 files: 360
`#print axioms` lines against 360 theorem declarations, 0 errors, 0 sorryAx; 345 on the three standard axioms, 7
on propext and Quot.sound, 8 on propext; the 7 new on the three (`work/S/session62_axioms.txt`).

- The factor 2, PROVED (kernel):
  - `FW_of_lt_two`: rows p >= 5, L >= 1: N(L)/P <= (1 - d)^L and P (1 - d)^L < 2 give N(L) = 0 (from
    `Nwin_twin_even`).
  - `Nwin_anti`: a longer window has at most as many struck starts.
  - `FW_two`: the lemma at one L <= W with P (1 - d)^L < 2 gives N(W) = 0.
  - `FW_iff_classes_two`: under P (1 - d)^L < 2 the lemma at L is D_f <= 0 at the five classes of the row 5
    (hypothesis P (1 - d)^L < 2 in place of < 1).
  - `lt_two_of_rate`: the C0 form with the factor 2, ln P - ln 2 < L (-ln(1 - d)) gives P (1 - d)^L < 2.
- What the factor 2 buys, computed: the least L with P (1 - d)^L < 2 against < 1 and W:

| q | 5 | 7 | 11 | 13 | 17 | 19 | 23 | 29 | 31 | 37 | 41 | 43 | 47 | 97 | 131 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W | 3 | 7 | 18 | 26 | 45 | 57 | 84 | 135 | 155 | 222 | 273 | 301 | 360 | 1,552 | 2,838 |
| L for < 1 | 2 | 7 | 14 | 25 | 38 | 54 | 73 | 94 | 118 | 144 | 173 | 203 | 236 | 672 | 1,077 |
| L for < 2 | 1 | 6 | 13 | 23 | 36 | 51 | 70 | 91 | 115 | 141 | 169 | 199 | 232 | 666 | 1,071 |

  The factor 2 moves the length FW needs down by 1 to 7 columns on these machines; FW at 5..19 needs the lemma
  at L = 51 (W = 57).
- C1 in two teeth: not reached in the kernel. The first step that does not go through is the termwise bound of
  the comb terms: S(L) d^2 = sum over g > 1 of (c_g/g)(W_g(L) - 4^omega(g) L/g), and the term of g = 35 (rows 5,
  7) is positive at L = 5 (W_35(5) = 3 against 16 * 5/35 = 2.29). The goal left (OPEN): this sum <= 0 for
  L <= q <= 3L + 1 (the reduction of session 52 to the rows up to 3L + 1).

## 5. Scorecard

| prediction | by | result |
|---|---|---|
| every drop covered by its linked gains | owner | held (T3h, 0 exceptions) |
| T3h 0 exceptions on the 15 classes | mine | held |
| T3h-greedy 0 exceptions | mine | held |
| the row 7 links alone pay 54 of 57, the other 3 through the row 11 or 13 | mine | held (54; the 3 are one drop per machine, paid through the rows 11 and 13 at distance 4) |
| share of the gains used below one half | mine | held (0.044 to 0.299) |

## 6. The ledger of line S, sessions 50 to 62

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

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57).

## 7. Where line S stands

PROVED in the kernel, added this session: a drop needs a link (`no_link_no_drop`); a forward plan of payments
gives the prefix bound (`t3h_prefix`); the factor 2 of N(L) even (`FW_of_lt_two`, `Nwin_anti`, `FW_two`,
`FW_iff_classes_two`, `lt_two_of_rate`). 360 theorems in 26 files, axioms propext, Classical.choice,
Quot.sound or fewer.
MEASURED: T3h on the five classes of the row 5, 5..19 to 5..29, 57 drops, 0 exceptions; every payment is a phase
link (the row 7 at distance 5, the rows 11 and 13 at distance 4, the row 29 at distance 10).
FALSE AS STATED: T3h for every machine (the machines with 59.5 <= ln q <= 93.5 at L = 10^9 + 1, by
`exists_class_above` and the session 57 instance).

The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), now needed only at one L <= W with P (1 - d)^L < 2
(`FW_two`), equivalently every class of the row 5 empty there. OPEN. The open piece: T3h-W at L >= q (payments
along the links in both directions inside the window).

## 8. Next test

Build a machine-size family where a class of the row 5 has a negative prefix (the session 57 mechanism: a class
of the rows up to y in phase), at a size the enumeration reaches, and test there T3h-W at L >= q against the
causal T3h: pre-register which drops are paid by later gains, by which rows, and whether every row p <= L
completing its period in the window is what supplies them. Kernel alongside: C1 in two teeth, the comb sum on
L <= q <= 3L + 1.
