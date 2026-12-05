# Session 70: the peaks

Line S, main line.

## 0. Check, correction and direction

The owner's check of session 69: 0 differences in the kernel and in Part 1.
- LineSK30Window rebuilt alone with one thread: 0 errors, 0 warnings. The owner's #print axioms over
  `twin_phase_on`, `death_row_pinned` and `rigid_window` shows the three axioms and 0 sorryAx.
- Part 1, by the owner's own code on the 91 tuples: T1 exceptions 0, 1, 4; T2 exceptions 0, 0, 0; least R2 - A 2,
  1, 0. The T1 instance (R2 = {7, 17, 19, 23}), the largest tuple (R2 = {11, 23, 29}) and the Part 2 example
  reproduced.
- The Part 2 cover search was not re-run by the owner.

Correction to session 69, table 3.2. The entry "none (c* - 1 not fixed)" holds on 5..19 only.

On 5..29, c* - 1 is fixed in class 0 (42) and class 1 (41), and no tuple ends there. The mechanism: the only tuple
alive at c* - 1 is the tuple alive at c*, and row 13 strikes c* - 1 in class A. The column c* - 1 is a pin of row
13, the copy three periods on of its pin 3 (class 0) or 2 (class 1).
- Class 0: alive at 40 (c* - 3), 10 tuples; at 42, 1 tuple, (4, 2, 3, 16, 8, 7, 10).
- Class 1: (3, 1, 2, 15, 7, 6, 9), the same tuple shifted by one column.
- Classes 2, 3, 4: c* - 1 is not fixed.

On 5..23, c* - 1 is fixed in classes 0 (32) and 1 (31), as session 69 used. Eight tuples end there in each class.
The tuple alive at c* strikes c* - 1 by row 19 alone in class A (its pin 32 or 31, the copy of 13 or 12). Script
`work/S/session70a.py`.

## 1. Pre-registration (written before the runs)

### Part 1, kernel (done before Part 2; section 3)

- `neighbour_end_ge`: N1 as a named theorem.
- `IsPeak` and `peak_row_pinned`: the peak law.
- `exists_peak_above`: every run end is at most the end of some peak; the walk along the moves that pass e
  terminates.
- `death_peak`: the death c* is the largest end over the peaks.

### Part 2, the peaks on 5..19, 5..23, 5..29

A peak at e is a valid tuple that strikes every fixed column below e, leaves e open, and has no one-row move that
keeps the fixed columns below e struck and strikes e.

Reduction, written before the run from `move_keeps_iff`. Take a row at phase u with h = 3^-1 mod p. Its two
phases on e are e and e - h. Because the row leaves e open, u is not e and u + h is not e.
- The phase e misses every class B pin. It misses a class A pin iff u != e + h.
- The phase e - h misses every class A pin. It misses a class B pin iff u + h != e - h.

So a tuple ending at e is a peak iff every row has a pin, and every row pinned in one class only has its new
residue not congruent to e mod p. The new residue is u - h for A pins and u + 2h for B pins, the residue the
one-class move adds. A row pinned in both classes never allows a move onto e. A row with no pin always allows
one.

Search, from the pins: the cover search of session 69 over the fixed columns up to c*.
- At the first fixed column x not struck by the placed rows, the lowest unplaced row striking x is placed there
  (lower unplaced rows barred at x).
- A row never placed has no pin. Its pin would be the first uncovered column at some step, struck by it alone.
  So only the covers that place every row can give peaks, and the search stops at each such cover.
- The cover's end e is the next uncovered fixed column. Every run ends at or before c* (`death_peak`).

Gates:
- (a) every rigid tuple ending at e is a peak (its rows are pinned in both classes), so the rigid peaks equal the
  rows of s68_rigid_{q}.npz (3, 28, 60);
- (b) the peaks at c* number 255, 11 and 5 (the tuples alive at c*, session 65);
- (c) on 5..19, every cover's peak verdict agrees with the definition checked move by move (all p phases of
  every row);
- (d) on 5..19 and 5..23, the peaks at c* - 2 agree with the session 69 cover over e >= c* - 2 checked move by
  move.

P1. Statement: "every peak with e >= c* - 2 is rigid or has at most one row pinned in one class only".
- Prediction: FALSE AS STATED on 5..19. At c* session 69 counted 238 of the 254 non-rigid tuples with 2 to 4 rows
  pinned in one class, and every tuple at c* is a peak (P2).
- Prediction: FALSE on 5..23 as well, with at least one peak at c* - 1 or c* - 2 with two such rows.
- Prediction: holds on 5..29, since every tuple with e >= c* - 2 there is rigid (session 69).
- The refuting instances are listed with the pins of every row.

P2. Statement: "the peaks with e = c* are the tuples alive at c*".
- Prediction: holds, 0 exceptions, forced by `death_peak` (every tuple ending at c* is a peak; a peak at c* ends
  at c* by definition).

P3. The peaks per e.
- Prediction: the least peak end in each class is at least the (m + 1)-th fixed column, since m rows with
  distinct pins need |E| >= m.
- Prediction: the count of peaks per e rises and then falls, and its largest value lies below c* - 5 on every
  machine.
- Prediction: the rigid share of the peaks is below 1 per cent on every machine.
- Refuted, respectively, by a peak below f_{m+1}, by a largest count at e >= c* - 5, and by a rigid share at or
  above 1 per cent.

P4. The kinds. For each peak, k = the number of rows pinned in one class only.
- Prediction: the most common k over all peaks is 2 or 3 on every machine.
- Refuted otherwise.

Mechanism to report first: at a peak, for each row pinned in one class only, why the neighbour move misses e. The
move adds the new residue u - h or u + 2h, and e lies off that residue.

### Part 3 (only if Part 2 is done)

The one-class move graph on the tuples with e >= c* - 2. The vertices are the tuples; the edges are the one-class
moves (both ends have e >= c* - 2, by N1). Its components, their sizes and their largest e.

M1. Statement: "every non-rigid tuple at c* - 2 is joined by a path of one-class moves to a tuple at c*".
- Prediction: FALSE AS STATED on 5..19, with at least 50 exceptions. A tuple at c* - 2 that is a peak, and whose
  component holds only peaks at c* - 2, has no such path.
- 5..23: prediction, exceptions present.
- 5..29: vacuous (no non-rigid tuples at c* - 2).
- Refuted by 0 exceptions on 5..19.

## 2. Part 1, the kernel: `LineSK31Peak`

`C:/dev/primes/proofs/LineSK31Peak.lean` imports `LineSK30Window` and holds 7 theorems and 2 definitions. It
compiled alone with one thread in 25 s, with 0 errors and 0 warnings; the olean is written. Two iterations
were needed: an implicit argument to `min'_le`, and an unused section instance.

- `neighbour_end_ge` (N1), PROVED from `one_class_neighbour` and `valid_set`. A valid tuple has a row i pinned
  in one class over the fixed columns below e. Then it has a one-row neighbour u' < p, u' != f, which is valid,
  strikes every fixed column below e, and leaves open only fixed columns at e or later.
  - The proof needs no hypothesis that the tuple strikes the columns below e. The one-class hypothesis already
    makes row i strike every column that the other rows leave open.
- `EndsAt`, `IsPeak` (definitions). A tuple ends at e when e is fixed, it strikes every fixed column below e and
  it leaves e open. A peak at e is a valid tuple ending at e with no one-row move that keeps the fixed columns
  below e struck and strikes e.
- `peak_row_pinned` (the peak law), PROVED. Every row of a peak has a pin below e, and every phase of that row on
  e misses one of its pins. The proof is that of `death_row_pinned`, with the death replaced by the peak
  condition through `move_keeps_iff`.
- `peak_card`, PROVED. A peak of m rows has m distinct pins below e, so m <= |E| and e is at least the (m+1)-th
  fixed column. Pins of different rows differ by `opnOff_other`.
- `exists_end`, PROVED. A tuple that leaves some fixed column open ends at the least such column.
- `exists_peak_above`, PROVED. Hypothesis: every valid tuple leaves some column of the finite set Fx of fixed
  columns open (Fx one period, say). Then every run end is at most the end of some peak.
  - The walk goes from a tuple that is not a peak to its move that passes e.
  - The new tuple ends at some e2 > e: below e it is struck, and e itself is struck.
  - The number of columns of Fx at or above the end drops strictly at each step. This is the induction, so the
    walk terminates.
- `death_peak`, PROVED. In a class dying at c (c fixed), every tuple ending at c is a peak, and every run end is
  at most c. So c* is the largest end over the peaks, and the tuples alive at c* are the peaks at c*.
- `hit_set_opn` (helper): a move onto x makes x struck.

Audit (`work/S/session70_axioms.txt`; LineSAxioms regenerated with K31): 456 theorems in 34 files, all 456
printed, 0 errors, 0 sorryAx.
- 430 depend on propext, Classical.choice and Quot.sound, 17 on propext and Quot.sound, 9 on propext alone.
- The 7 theorems of K31 are among the 430.

## 3. Part 2, results: the peaks

Script `work/S/session70.py`: the cover search from the pins, over the fixed columns up to c*. Output
`s70_peaks_{q}.json`.

The covers that place every row number 1724, 1724, 1432, 1600, 1600 on 5..19, 14,359 to 14,663 per class on
5..23, and 130,985 to 150,082 per class on 5..29. The whole run takes 6 s.

Gates, all held:
- (a) the rigid peaks are exactly the rigid tuples of s68_rigid_{q}.npz, class by class (1, 1, 1, 0, 0; 5, 5, 4,
  7, 7; 11, 11, 10, 14, 14);
- (b) the peaks at c* are the tuples alive at c* of session 65, as sets of tuples (255, 11, 5);
- (c) on 5..19, the verdicts of all 8080 covers agree with the definition, checked move by move over every phase
  of every row;
- (d) the peaks at c* - 1 and c* - 2 agree with the session 69 cover over e >= c* - 2, checked by the definition
  (`work/S/session70b.py`).

### 3.1 Mechanism

At a peak every row has a pin. A row pinned in both classes allows no move onto e. A row pinned in class A only
has two phases on e:
- the phase e - h misses its A pins;
- the phase e keeps them iff u = e + h, i.e. iff e is congruent to u - h.

That phase e is the one-class move u - h. Its new class strikes the residue u - h, which falls on e exactly when
e is congruent to u - h mod p. A row pinned in class B only works the same way, with the new residue u + 2h.

So at a peak, for every row pinned in one class only, the neighbour move misses e because e lies off the new
residue. The move keeps the fixed columns below e struck (N1) and leaves e open; nothing else is needed.

Example, the P1 instance below: 5..19, class 0, (3, 2, 5, 6, 7), e = 25 = c*.
- Row 11 (phase 2, h = 4, A pins 2 and 13): its new residue is 2 - 4 = 9 mod 11 (columns 9, 20, 31), and 25 is 3
  mod 11.
- Row 13 (phase 5, h = 9, A pins 5 and 18): its new residue is 5 - 9 = 9 mod 13 (columns 9, 22, 35), and 25 is
  12 mod 13.
- Both neighbours leave 25 open. The tuple is a peak with k = 2.

The least peaks are exact partitions. In every one of the 15 classes the least peak end is the (m+1)-th fixed
column. Every peak there has one pin per row and no other strike below e, so all m rows are pinned in one class
(k = m): 140, 140, 56, 136, 136; 984, 984, 432, 1040, 1040; 2444, 2444, 4556, 7968, 7968 peaks.

### 3.2 Results against the pre-registration

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| covers placing every row | 8080 | 70,760 | 730,641 |
| peaks | 5529 | 41,730 | 400,634 |
| rigid peaks (share) | 3 (0.054%) | 28 (0.067%) | 60 (0.015%) |
| least peak e = f_{m+1} | 15 of 15 classes, across the three machines | | |
| e with the most peaks, class 0 (count) | 13 (348) | 15 (1519) | 17 (15,553) |
| k over all peaks (mode) | 0: 3, 1: 57, 2: 305, 3: 1327, 4: 2885, 5: 952 (4) | 0: 28, 1: 230, 2: 1389, 3: 5049, 4: 12,224, 5: 15,526, 6: 7284 (5) | 0: 60, 1: 967, 2: 6292, 3: 21,905, 4: 63,067, 5: 112,273, 6: 126,858, 7: 69,212 (6) |
| peaks at c* (k) | 255 (0: 1, 1: 16, 2: 92, 3: 122, 4: 24) | 11 (all rigid) | 5 (all rigid) |
| peaks at c* - 1 | none (not fixed) | 16 (0: 6, 1: 8, 2: 2) | 0 |
| peaks at c* - 2 | 246 | 26 | 3 (all rigid) |

Peaks per e, class 0:
- 5..19: 10: 140, 12: 144, 13: 348, 15: 152, 17: 20, 18: 120, 20: 144, 22: 12, 23: 31, 25: 20.
- 5..23: 12: 984, 13: 1244, 15: 1519, 17: 1077, 18: 878, 20: 604, 22: 513, 23: 784, 25: 444, 27: 79, 28: 193,
  30: 31, 32: 8, 33: 1.
- 5..29: 13: 2444, 15: 10286, 17: 15553, 18: 8701, 20: 8177, 22: 5771, 23: 10778, 25: 6971, 27: 4016, 28: 3953,
  30: 2514, 32: 1026, 33: 346, 35: 217, 37: 40, 38: 12, 40: 8, 43: 1.
- The full tables for all 15 classes are in the json files. Classes 0 and 1, and classes 3 and 4, are the same
  tables shifted by one column.

P1 "every peak with e >= c* - 2 is rigid or has at most one row pinned in one class only": FALSE AS STATED.
- On 5..19 the refuting instance is class 0, (3, 2, 5, 6, 7) on the rows 7..19, e = 25 = c*. Rows 11 (A pins 2,
  13) and 13 (A pins 5, 18) are pinned in class A only. Rows 7 (A 3, 10; B 8, 15, 22), 17 (A 23; B 12) and 19
  (A 7; B 20) are pinned in both. At c* alone, 238 peaks have k >= 2.
- On 5..23 the refuting instance is class 0, (3, 3, 1, 13, 12, 20), e = 32 = c* - 1. Row 11 is pinned in class B
  only (7, 18) and row 19 in class A only (12). Class 2 also has two such peaks at 31, e.g. (6, 1, 8, 4, 15, 3)
  with row 17 B only (10) and row 23 A only (3, 26).
- On 5..29 it holds: all 8 peaks with e >= c* - 2 are rigid.
- The prediction (false on 5..19 and 5..23, holds on 5..29) held.

P2 "the peaks with e = c* are the tuples alive at c*": held, 0 exceptions, equal as sets on all three machines.
PROVED (`death_peak`).

P3:
- least peak e >= f_{m+1}: held. PROVED (`peak_card`), and met with equality in all 15 classes.
- the largest count per e lies below c* - 5: held (at c* - 12, c* - 18, c* - 26 in class 0).
- the rigid share is below 1 per cent: held (0.054, 0.067, 0.015 per cent).

P4, the most common k is 2 or 3: refuted. The mode is m - 1 on every machine (4, 5, 6).

## 4. Part 3, results: the one-class move graph on the tuples with e >= c* - 2

Script `work/S/session70b.py`. The vertices are the tuples of the session 69 cover. The directed edges are the
one-class moves, and every edge stays inside the vertex set (asserted, N1). The components are weak (edges taken
both ways).

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| tuples / edges | 652 / 1781 | 58 / 47 | 8 / 0 |
| components per class | 10, 10, 12, 16, 16 | 6, 6, 10, 6, 6 | 1, 1, 2, 2, 2 |
| largest component (its e) | 49 (25 at c* - 2, 24 at c*), classes 2 to 4 | 4 (all at c* - 2) | 1 |
| non-rigid at c* - 2 | 395 | 25 | 0 |
| M1 exceptions | 141 | 18 | none (vacuous) |

M1 "every non-rigid tuple at c* - 2 is joined by a path of one-class moves to a tuple at c*": FALSE AS STATED.
- 141 exceptions of 395 on 5..19: 26, 26, 21, 34, 34 by class.
- 18 of 25 on 5..23, all in class 2 (18 of 19); in classes 3 and 4, 0 of 3 each.
- The prediction (at least 50 exceptions on 5..19, some on 5..23) held.

The refuting instance on 5..19 is class 0, (3, 2, 7, 5, 18), e = 23. Its one-class moves are rows 11 (A), 13 (A)
and 17 (A), and each lands at a tuple that ends at 23:
- row 11 (phase 2, h 4): new residue 9 mod 11 (9, 20, 31);
- row 13 (phase 7, h 9): new residue 11 mod 13 (11, 24);
- row 17 (phase 5, h 6): new residue 16 mod 17 (16, 33).

None of them lands on 23, and the same holds along the whole component of 8 tuples at 23.

Mechanism:
- A path from c* - 2 reaches c* only through a move whose new residue lands on e = c* - 2. In every class with an
  exception, the next fixed column after c* - 2 is c*.
- Every exception is a peak at c* - 2 (141 of 141, 18 of 18), and its whole weak component lies at c* - 2.
  Directed and undirected reachability give the same exceptions.
- The non-rigid peaks at c* - 2 that are not exceptions (4 + 4 + 31 + 32 + 32 on 5..19) reach c* through a
  one-class move to a non-peak at c* - 2, whose own move then passes e.

Components that hold a rigid tuple: a rigid tuple at c* or c* - 2 makes no move. A tuple at c* - 2 can move onto
it when the move passes e (for example a component of 3 in class 2 of 5..19: two tuples at 21 and one rigid tuple
at 23). A rigid tuple is isolated only among tuples with the same window or a larger one.

## 5. The ledger of line S, sessions 50 to 70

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

FALSE AS STATED this session:
- P1, "every peak with e >= c* - 2 is rigid or has at most one row pinned in one class only". The refuting
  instance is 5..19, class 0, (3, 2, 5, 6, 7), e = 25 = c*: rows 11 and 13 are pinned in class A only. A second
  is 5..23, class 0, (3, 3, 1, 13, 12, 20), e = 32: row 11 is B only and row 19 A only.
- M1, "every non-rigid tuple at c* - 2 is joined by a path of one-class moves to a tuple at c*". The refuting
  instance is 5..19, class 0, (3, 2, 7, 5, 18), e = 23. There are 141 exceptions on 5..19 and 18 on 5..23.
- P4, "the most common k is 2 or 3" (the mode is 4, 5, 6).
- The session 69 table entry "c* - 1 not fixed" for 5..29 (classes 0 and 1 have it fixed). Corrected in
  session 69, table 3.2.

Written only after this session: the peak reduction of section 1 (a tuple ending at e is a peak iff every row is
pinned and every row pinned in one class only has its new residue off e). Its forward half, every row pinned, is
in the kernel (`peak_row_pinned`).

## 6. Where line S stands

PROVED in the kernel, added this session:
- N1 as `neighbour_end_ge`;
- the peak law;
- m <= |E| at a peak;
- every run end lies below some peak end (KH, a finite set of fixed columns);
- c* is the largest peak end.

The kernel holds 456 theorems in 34 files, on the axioms propext, Classical.choice and Quot.sound or fewer.

The class death is now a statement about the peaks: c* = the largest e at which a peak exists (`death_peak`,
`exists_peak_above`).

MEASURED on 5..19, 5..23, 5..29:
- the peaks run from exact partitions at f_{m+1} up to c*;
- their counts per e rise to a largest value near c* - 12 to c* - 26 and fall to 255, 11, 5 at c*;
- at c* the peaks are rigid on 5..23 and 5..29.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN.

The rigid tuples: a tuple rigid at r ends its run before r + q (MEASURED); A <= R2 (MEASURED, mechanism OPEN).

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked).

## 7. Next test

The descent of the peaks, on 5..19, 5..23, 5..29, from the peak files of this session.

For each peak at e above f_{m+1}, its one-row neighbours that are peaks with a smaller end. Statement to test:
"every peak at e > f_{m+1} has a one-row neighbour that is a peak with a smaller end", with its exception count.
If it holds, the peaks form a ladder from the exact partitions at f_{m+1} to c*.

Pre-register first, with the prediction and the refuting instance. The mechanism to report: which row moves, from
which pin, and which column of E it leaves open in the lower peak.
