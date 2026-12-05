# Session 71: the peak test in the kernel, and the descent of the peaks

Line S, main line. The peaks are the object of the main line: with `death_peak`, FW in the class a is exactly "no
peak ends at a fixed column >= L2".

## 0. Check and direction

The owner's check of session 70: 0 differences.
- LineSK31Peak rebuilt alone with one thread: 0 errors, 0 warnings. The owner's #print axioms over its 7 theorems
  shows the three axioms and 0 sorryAx.
- The peaks, by the owner's own full enumeration with the peak test taken from the definition:
  - 5..19: 5529 peaks, 3 rigid, 255 at c*.
  - 5..23: 41,730 peaks, 28 rigid, 11 at c*.
  - The peaks at c* equal the tuples ending at c* in every class. The least peak e is f_{m+1} in every class. The
    most common k is 4 and 5.
- Reproduced: the P1 instance, the M1 instance (k = 3) and the 5..29 c* - 1 correction.
- The 5..29 peak count and the move graph components were not re-run by the owner.

## 1. Pre-registration (written before the runs)

### Part 1, kernel (done first; section 2)

- `peak_iff`: the reduction of session 70 as one theorem.
- `both_pinned_passes`: the step "a row pinned in both classes allows no move onto e" as its own lemma.
- `cstar_pinned`: c is the largest end of a valid tuple with every row pinned below its end.

### Part 2, the descent of the peaks (all peaks of 5..19, 5..23, 5..29, from the session 70 search)

A one-row neighbour of a peak at e: the same tuple with one row at another phase. A descent neighbour is a
one-row neighbour that is a peak, with end e' < e.

Forced before the run: the descent move un-strikes e'. The column e' < e is struck in the upper peak and open in
the neighbour, so the moved row was its only striker: e' is a pin of the moved row in the upper peak.

D1. Statement: "every peak at e > f_{m+1} has a descent neighbour".
- Prediction: holds with 0 exceptions on 5..19 and 5..23, and with at most 1 per cent exceptions on 5..29.
- Refuted by one peak at e > f_{m+1} with no descent neighbour. The exceptions are listed with their pins.

D2. Statement: "the least step e - e' over the descent neighbours equals the gap from e to the next fixed column
below it", i.e. a descent neighbour ends at the fixed column just below e.
- Known before the run: on 5..29, class 0 has no peak at 42 = c* - 1 and class 2 has no peak at 40. So the peaks
  at 43 (class 0) and 41 (class 2) are exceptions, and the ladder has no rung at those columns.
- Prediction: FALSE AS STATED on 5..29. On 5..19 and 5..23 it holds for at least 60 per cent of the peaks with
  e > f_{m+1}.
- Refuted (the 60 per cent prediction) below 60 per cent.

D3. The number of peaks at each fixed column from f_{m+1} to c*, in every class.
- These counts were printed in session 70, so no blind prediction of them is possible here. They are recorded as
  read.
- The new quantity is the rung width: the number of peaks at each e that are the descent neighbour of some peak
  above.
- Prediction: every peak at the top three peak ends of a class is reached by the descent from above or is at c*.
  Every rung below c* holds at least one descent target.
- Refuted by a peak end below c* (with peaks above it) that no descent reaches.

Mechanism to report first, for each descent move:
- which row moves, and its kind in the upper peak (pinned in both classes, A only, B only);
- the class of the lost pin e';
- the kind of the moved row in the lower peak, and the pin that keeps it pinned there.

### Part 3 (only if Part 2 is done): the top of the ladder in the pins' own terms

For the peaks at c* and c* - 2: the columns of E struck by two or more rows, the rows, and whether each such column
is the residue repeat of a pin. A column x struck by row p in class kappa is the residue repeat of a pin when row p
has a pin in class kappa, since every strike of a class shares its residue mod p.

Q1. Statement: "a peak at e has at least e - f_{m+1} columns struck twice or more below e".
- Prediction, from a count written before the run: FALSE AS STATED for every peak except those at f_{m+1} and at
  most those at the next column.
  - D (the columns struck twice or more) is |E| minus the pins, and there are at least m pins (`peak_card`). So
    D <= |E| - m, the number of fixed columns in [f_{m+1}, e).
  - That number is below e - f_{m+1} as soon as [f_{m+1}, e) holds a column that is not fixed. Two of every five
    consecutive columns are not fixed, so this happens for every e >= f_{m+1} + 2.
- The exception count is reported per machine with D, the pins, and e - f_{m+1} side by side.

## 2. Part 1, the kernel: `LineSK32PeakIff`

`C:/dev/primes/proofs/LineSK32PeakIff.lean` imports `LineSK31Peak` and holds 9 theorems and 1 definition. It
compiled alone with one thread in 31 s, with 0 errors and 0 warnings; the olean is written.
- Iterations: binder types in two `have`s, a sequencing combinator, the reserved word `local` as a section name,
  and `simp_all` reaching the recursion limit (replaced by explicit Bool cases).
- The last two theorems were added after Part 2 (section 3.1).

- `peak_iff`, PROVED. A valid tuple ending at e is a peak iff (1) every row has a pin below e (`AllPinned`), and
  (2) every row whose pins all lie in the - class has p not dividing 6(f - h + e) - 1, and every row whose pins
  all lie in the + class has p not dividing 6(f + h + e) + 1. Here h_p is any integer with p | 3h - 1.
  - In the Python convention these are the new residues u - h (class A pins) and u + 2h (class B pins) off e.
  - Forward direction: from `peak_row_pinned`, and from `one_class_move` with the phase f -/+ h (`exists_shift`),
    which strikes e when the residue condition fails.
  - Backward direction: every phase u' on e that keeps the pins struck is one of the following.
    - u' = f: then f strikes e, a contradiction, since e is open.
    - The one-class move: then e lies on its new residue (`one_class_onto`, in `ZMod p` by `linear_combination`).
    - A row pinned in both classes: excluded by `both_pinned_passes`.
- `both_pinned_passes`, PROVED, as its own lemma. A row pinned in both classes has no phase on e whose move keeps
  E struck while its own phase misses e. From `rigid_no_move`.
- `one_class_onto`, `hit_zmod`, `exists_shift`: the residue steps.
- `cstar_pinned`, PROVED. In a class dying at c (c fixed; every valid tuple leaves some column of Fx open):
  - every run ends at c or before;
  - every run end lies at or below the end e' <= c of a valid tuple with every row pinned below e';
  - every tuple ending at c has every row pinned.
  - So c is the largest end of a tuple with every row pinned, whenever some tuple ends at c. The proof combines
    `exists_peak_above`, `death_peak` and `peak_row_pinned`.
- `peak_local_max`, PROVED. A peak is a local maximum of the run end: every one-row neighbour that ends does so
  at or before e.
- `no_descent`, PROVED. A one-row neighbour of a tuple ending at e that ends below e is never a peak: the move back
  strikes every fixed column below the neighbour's end and the end itself. Helper: `opnOff_of_opn`.
- Together: two peaks with different ends are never one-row neighbours.

Audit (`work/S/session71_axioms.txt`; LineSAxioms regenerated with K32): 465 theorems in 35 files, all 465
printed, 0 errors, 0 sorryAx.
- 439 depend on propext, Classical.choice and Quot.sound, 17 on propext and Quot.sound, 9 on propext alone.
- The 9 theorems of K32 are among the 439.

## 3. Part 2, results: the descent of the peaks

Script `work/S/session71.py`. All peaks per class come from the session 70 cover search (`session70.run_class`).
For each peak at e > f_{m+1}, every one-row neighbour (each row, each other phase) was looked up in the set of
peaks.

### 3.1 Mechanism

There is no one-row descent from a peak to a peak. Suppose a neighbour ends at e' < e. Then e' is a pin of the
moved row in the upper peak, as written before the run. The move back restores that row and strikes e', and the
upper peak strikes every fixed column below e. So the neighbour has a one-row move that keeps its window struck
and strikes its end: it is not a peak (`no_descent`, PROVED after the run).

The peaks are the local maxima of the run end under one-row moves (`peak_local_max`). The ladder of peaks does
not exist as a chain of one-row moves. A one-row move down from a peak always lands on a non-peak, and the climb
from there (`exists_peak_above`) leads back up to a peak at or above the landing end.

### 3.2 Results against the pre-registration

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| peaks | 5529 | 41,730 | 400,634 |
| peaks at e > f_{m+1} | 4921 | 37,250 | 375,254 |
| with a descent neighbour | 0 | 0 | 0 |
| D1 exceptions | 4921 | 37,250 | 375,254 |

D1 "every peak at e > f_{m+1} has a descent neighbour": FALSE AS STATED, with every peak an exception.
- PROVED false for every peak: `no_descent`. A first refuting instance is 5..19, class 0, (2, 3, 5, 8, 10), e = 12,
  with one pin per row: 7: 2, 11: 3, 13: 5, 17: 8, 19: 10.
- The prediction (0 exceptions on 5..19 and 5..23) was refuted, by an argument that was available before the run
  and was missed.

D2 "a descent neighbour ends at the fixed column just below e": FALSE AS STATED, since no descent neighbour exists
(D1).

D3, the peaks at each fixed column from f_{m+1} to c* (read from session 70, as written).
- Every fixed column from f_{m+1} to c* carries peaks, except c* - 1 = 42 in classes 0 and 1 of 5..29 and 40 in
  class 2 of 5..29.
- From the largest count the counts fall to c* unevenly; for example 5..29, class 0: 40: 8, 42: 0, 43: 1.
- The rung width (the number of peaks that are some peak's descent target) is 0 at every e. That refutes the
  prediction "every rung below c* holds a descent target", by `no_descent`.

Peaks per fixed column, the full rows:

| class | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| 0 | 10: 140, 12: 144, 13: 348, 15: 152, 17: 20, 18: 120, 20: 144, 22: 12, 23: 31, 25: 20 | 12: 984, 13: 1244, 15: 1519, 17: 1077, 18: 878, 20: 604, 22: 513, 23: 784, 25: 444, 27: 79, 28: 193, 30: 31, 32: 8, 33: 1 | 13: 2444, 15: 10286, 17: 15553, 18: 8701, 20: 8177, 22: 5771, 23: 10778, 25: 6971, 27: 4016, 28: 3953, 30: 2514, 32: 1026, 33: 346, 35: 217, 37: 40, 38: 12, 40: 8, 42: 0, 43: 1 |
| 2 | 10: 56, 11: 152, 13: 196, 15: 136, 16: 130, 18: 222, 20: 24, 21: 52, 23: 63 | 11: 432, 13: 832, 15: 1204, 16: 1224, 18: 436, 20: 525, 21: 1192, 23: 666, 25: 185, 26: 402, 28: 169, 30: 40, 31: 20, 33: 1 | 13: 4556, 15: 10792, 16: 6892, 18: 8837, 20: 7649, 21: 8160, 23: 9901, 25: 5447, 26: 6001, 28: 4279, 30: 2165, 31: 1489, 33: 452, 35: 121, 36: 46, 38: 19, 40: 0, 41: 1, 43: 1 |
| 3 | 10: 136, 12: 92, 14: 184, 15: 310, 17: 230, 19: 24, 20: 66, 22: 76 | 12: 1040, 14: 1144, 15: 1270, 17: 1357, 19: 735, 20: 1266, 22: 944, 24: 183, 25: 556, 27: 241, 29: 43, 30: 56, 32: 3, 34: 4 | 14: 7968, 15: 3758, 17: 10743, 19: 13725, 20: 8876, 22: 9888, 24: 6095, 25: 7474, 27: 5491, 29: 2958, 30: 2427, 32: 1111, 34: 382, 35: 137, 37: 54, 39: 10, 40: 1, 42: 1 |

Classes 1 and 4 are classes 0 and 3 shifted by one column.

## 4. Part 3, results: the top of the ladder in the pins' own terms

The same script, at e = c* and e = c* - 2 for every peak, and Q1 over every peak.

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| peaks at c* / c* - 2 | 255 / 246 | 11 / 26 | 5 / 3 |
| every column struck twice or more is a residue repeat of a pin: at c* | 205 of 255 | 11 of 11 | 5 of 5 |
| the same at c* - 2 | 189 of 246 | 26 of 26 | 3 of 3 |
| Q1 holds: e = f_{m+1} / e = f_{m+1} + 1 / e >= f_{m+1} + 2 | 608 / 32 / 0 | 4480 / 768 / 0 | 25,380 / 1672 / 0 |
| Q1 fails: e = f_{m+1} + 1 / e >= f_{m+1} + 2 | 120 / 4769 | 1720 / 34,762 | 5844 / 367,738 |

The top in the pins' terms. On 5..29 the peak at c* in class 0, (4, 2, 3, 16, 8, 7, 10), has e = 43, |E| = 25 and
21 pins. Its D = 4 columns struck twice or more are:
- 2 (7B, 11A, 19B);
- 25 (7A, 13B);
- 30 (7B, 23A);
- 38 (13B, 23B).

Each of them is the residue repeat of a pin: every row striking it has a pin in that class. The peaks at c* - 2
in class 2 have D = 3, at 23 (7A, 13B), 28 (7B, 23A) and 36 (13B, 23B). On 5..23 the peak at c* in class 0 has
D = 2: 5 (13A, 23B) and 8 (7B, 11A, 17B).

On 5..19, 50 of the 255 peaks at c* (and 57 of the 246 at c* - 2) have a column struck twice or more where no
striking row has a pin in its striking class. Such a column is struck only by rows in their unpinned class, which
happens only for rows pinned in one class. The M1 peak (3, 2, 7, 5, 18) at 23 is not one of these: its columns
3 (7A, 13B), 17 (7A, 11B) and 22 (7B, 17A) each have a striking row with a pin in that class (7A, 7A, 7B and 17A).

Q1 "a peak at e has at least e - f_{m+1} columns struck twice or more below e": FALSE AS STATED.
- It holds only at e = f_{m+1}, and at f_{m+1} + 1 when D = 1. The prediction held.
- The count behind it is PROVED (from `peak_card`): D = |E| - (pins) <= |E| - m = the number of fixed columns in
  [f_{m+1}, e) < e - f_{m+1} for every e >= f_{m+1} + 2, since three consecutive columns are never all fixed.
- Refuting instance: 5..19, class 0, (3, 2, 5, 6, 7), e = 25: D = 1 against e - f_{m+1} = 15.
- At the top D is 1 to 4 on all three machines. The peaks at c* are near partitions: pins are 13 of 14 columns
  (5..19), 17 of 19 (5..23), 21 of 25 (5..29) in the instances above.

## 5. The ledger of line S, sessions 50 to 71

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

FALSE AS STATED this session:
- D1, "every peak at e > f_{m+1} has a one-row neighbour that is a peak with a smaller end". Every peak is an
  exception, by `no_descent`. The first instance is 5..19, class 0, (2, 3, 5, 8, 10), e = 12.
- D2, which needs D1.
- The D3 prediction "every rung below c* holds a descent target" (the rung width is 0).
- Q1, "a peak at e has at least e - f_{m+1} columns struck twice or more". The refuting instance is 5..19, class
  0, (3, 2, 5, 6, 7), e = 25: D = 1 against 15. It fails for every peak with e >= f_{m+1} + 2.

Written only after this session: the count of section 4 (D <= the fixed columns in [f_{m+1}, e)). The peak
reduction of session 70 is now in the kernel (`peak_iff`).

## 6. Where line S stands

PROVED in the kernel, added this session:
- the peak test `peak_iff`, with its step `both_pinned_passes`;
- the class death as the largest end of a pinned tuple (`cstar_pinned`, KH);
- the peaks as local maxima of the run end under one-row moves (`peak_local_max`, `no_descent`).

The kernel holds 465 theorems in 35 files, on the axioms propext, Classical.choice and Quot.sound or fewer.

FW in the class a is exactly "no peak ends at a fixed column >= L2" (`death_peak`). A peak is a local maximum of
the run end over the one-row moves, decided by its pins and by the new residues of its one-class rows
(`peak_iff`). The peaks with different ends are not joined by one-row moves.

MEASURED on 5..19, 5..23, 5..29:
- the least peaks are exact partitions at f_{m+1};
- the peaks at c* are near partitions, with 1 to 4 columns struck twice or more.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN.

The rigid tuples: a tuple rigid at r ends its run before r + q (MEASURED); A <= R2 (MEASURED, mechanism OPEN).

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked).

## 7. Next test

The link between peaks with different ends is two rows or more (`no_descent`). The next test is the two-row
neighbours of the peaks, on 5..19 and 5..23, from the peak sets of this session.

Pre-register first, with the prediction and the refuting instance:
- the statement "every peak at e > f_{m+1} has a two-row neighbour that is a peak with a smaller end", with its
  exception count;
- for the least step, the two rows that move, which pins they lose (in the upper peak the lower end e' is struck
  only by the two moved rows), and which new pins make the lower tuple a peak (by `peak_iff`).

The mechanism to report: for a two-row descent, how the second row's move blocks the move back that `no_descent`
uses.
