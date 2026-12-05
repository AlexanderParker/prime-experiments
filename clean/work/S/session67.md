# Session 67: the mirror walk on both legs, the walk steps of twins

Line S, side line. The rigid test of session 66 waits; it is not run this session.

## 0. Check and direction

The owner's check of session 66: 0 differences (LineSK28Rigid alone in 31 s, 0 errors, 0 warnings;
LineSAxioms 410 against 410 in 30 files, 0 sorryAx, 391 on the three axioms).

Direction: build the mirror walk on both legs with one set of rules (no factor step), then look for a
pattern in the walk steps of the walks that give a twin, on machines 5..q for q = 5 to 29, inside the
window (q, (q + 1)^2).

Definitions used here. Rows: the primes p with 5 <= p <= q; P their product. Left leg 6n - 1, right
leg 6n + 1, n >= 1. Open: no row divides the number. Home (-1, 1). Mirror N -> 6P - N. Window
(q, (q + 1)^2). A stop: an open number of a leg; inside the window every stop is prime. A twin column:
a column n with both cells in the window and both open. h_p = 3^-1 mod p.

One correction to the brief, found while writing the kernel. The brief says: row p strikes the right
leg at column n exactly when it strikes the left leg at column n - h_p. FALSE AS STATED: row 5 has
h_5 = 2; it strikes the right leg at column 4 (25 = 5 * 5) and not the left leg at column 2 (11). The
shift goes the other way: row p strikes the right leg at column n exactly when it strikes the left leg
at column n + h_p (PROVED, `MirrorLegs.shift_law`: 6(n + h) - 1 = (6n + 1) + 2(3h - 1)). The false
direction is in the kernel as `MirrorLegs.shift_minus_false`. Below, "the shifted strike" of a row
blocking a right cell at n is its left strike at n + h_p, and of a row blocking a left cell at n its
right strike at n - h_p; the column the brief named (n - h_p from a right cell, n + h_p from a left
cell) is recorded separately as "the brief's column".

## 1. Part 1, the kernel: `MirrorLegs`

`C:/dev/primes/proofs/MirrorLegs.lean`, imports `LeftPrimeWalk` and Mathlib's Bertrand. Compiled
alone with one thread in 19 s, 0 errors, 0 warnings; olean written. The side e in {-1, +1} is a
parameter of every theorem; the legs share every proof; no factor step is used.

| part | statement | status |
|---|---|---|
| (a) | the home member e of the leg e is open on every machine | PROVED, `home_open` |
| (b) | the mirror image of the other leg's home, 6P + e, lies on the leg e (column P) and is open | PROVED, `mirror_home` |
| (c) | the first open number of the leg e above home exists, at a column at most P (so at most 6P + e) | PROVED, `first_stop` |
| (d) | an open number of the leg e above home and below (q + 1)^2 is a prime above q | PROVED, `window_prime` (through `LeftPrimeWalk.open_lt_sq_prime`) |
| (a)-(d) | one statement | PROVED, `leg_walk` |
| (e) | the first stop of the leg e lies below (q + 1)^2 iff the leg e holds a prime in (q, (q + 1)^2) | PROVED, `lands_iff_first`, `lands_iff_prime` |
| (e) | for q >= 5 one leg lands: the Bertrand prime of (q, 2q] lies on one leg, below (q + 1)^2 | PROVED, `one_leg_lands` |
| (e) | both legs land for 5 <= q < 788537 | PROVED, `both_legs_land_upto` |
| (e) | both legs land for every q >= 5 (`LandsInWindow e q`) | OPEN on both legs |

The proof of (e) for every q stops on both legs at the same goal, one per leg:

    ∀ q ≥ 5, ∃ n ≥ 1, (6n + e) prime ∧ q < 6n + e < (q + 1)^2,   e = -1 and e = +1.

What goes through: the walk of each leg reaches a stop by the mirror (column P), and a stop below
(q + 1)^2 is a prime; the landing below (q + 1)^2 is equivalent to a prime of that leg in the window
(PROVED both ways). Bertrand places one prime in (q, 2q], which lands one leg, the leg of that prime;
which leg is not fixed by the argument. Neither leg has a construction that places an open number of
that leg below (q + 1)^2 for every q. The left leg's factor step does not give one: it makes the first
open left number prime, but places it only below 6P - 1. For the finite range the kernel uses two
chains, each prime below the square of the previous plus one: right 31, 1021, 1044457; left 29, 887,
788537 (each certified by `norm_num`; the next links, about 1.1e12 and 6.2e11, exceed the kernel's
recursion depth for `norm_num`).

The other theorems of the file:

- `shift_law`: with p | 3h - 1, p | 6n + 1 iff p | 6(n + h) - 1. PROVED.
- `shift_minus_false`: the version with n - 2 fails at row 5, column 4. PROVED.
- `twin_cell_iff`: with p prime >= 5, p | 3h - 1, p | 6L - 1, row p strikes the left cell of column n
  iff p | n - L, and the right cell iff p | n - L + h. So row p leaves both cells of column n open iff
  the columns since its last left strike, d_L = (n - L) mod p, are neither 0 nor p - h; equivalently
  the columns since its last right strike, d_R = (d_L + h) mod p, are neither 0 nor h. PROVED.
- `twin_neighbour_five`: a column open to row 5 on both legs has n = 0, 2 or 3 mod 5; at n = 0 row 5
  strikes the right cell of column n - 1 and the left cell of column n + 1; at n = 2 the left cell of
  n - 1; at n = 3 the right cell of n + 1. PROVED.
- The factor step stays the left leg's own extra fact (`LeftPrimeWalk.left_factor`); not used.

## 2. Part 2, pre-registration (written before the run)

Machines q = 5, 7, 11, 13, 17, 19, 23, 29. Cells (leg, n) with q < 6n + e < (q + 1)^2. A gap: the
columns strictly between two consecutive twin columns of the window. The gap word: one letter per
column of the gap, L (only the left cell is a stop), R (only the right), 0 (neither); a column with
both is a twin and ends the gap.

W1. "Between consecutive twins the two legs have the same number of stops." Prediction: FALSE AS
STATED; equal in 15 to 45 per cent of the gaps pooled over the eight machines; |#L - #R| <= 3 in at
least 90 per cent. Refuted if the equal share is outside [0.15, 0.45] or the <= 3 share below 0.90.
Child if equality holds far more often than chance: the mirror of the gap (the word reversed with L
and R exchanged).

W2. "Every gap has a stop on each leg." Prediction: FALSE AS STATED, already on the machine 5 (the gap
between the twin columns 3 and 5 is the column 4, left 23 a stop, right 25 blocked). Refuted if it
holds.

W3. "Inside a gap the stops alternate between the legs (read in column order, no two consecutive stops
on the same leg)." Prediction: FALSE AS STATED; holds in 30 to 60 per cent of gaps with at least two
stops. Refuted outside that band.

B1. "The shifted strike of every blocking row is a blocked cell, and never lies at a twin column."
Prediction: 0 exceptions (it is `shift_law`; the row strikes the other leg there). Refuted by one
exception.

B2. "The brief's column (n - h_p from a right cell, n + h_p from a left cell) is never struck by the
same row." Prediction: 0 exceptions (2h_p is not 0 mod p). For the status of the cell there: the stop
share within 0.10 of that leg's open share in the window, the twin-column share within 0.05 of the
twin-column share of the window, on each machine. Refuted if any machine is outside.

B3. "A blocked cell between two twins is blocked by one row." Prediction: FALSE AS STATED; one row on
at least 80 per cent of the blocked cells on each machine. Refuted below 0.80.

A1. "At every twin column t, row 5 strikes a cell of column t - 1 or of t + 1, by the rule of
`twin_neighbour_five`." Prediction: 0 exceptions. The classes t mod 5 = 0, 2, 3 each between 0.2 and
0.45 of the twins pooled.

A2. "Both cells of the column before a twin are stops only at t = 3 mod 5; of the column after, only
at t = 2 mod 5." Prediction: 0 exceptions (from A1). The count of such columns is small (at most 3 per
machine).

A3. Which rows block the cells of t - 1 and t + 1: prediction: row 5 blocks at least 40 per cent of
the blocked neighbour cells, row 7 at least 15 per cent, pooled. Refuted below either.

F1. "The first twin above q lies within 3 columns of the window's first column." Prediction: holds on
all eight machines (q = 5, 7: twin column 2, 11 and 13; q = 11, 13: column 3, 17 and 19; q = 17, 19,
23: column 5, 29 and 31; q = 29: column 7, 41 and 43). Refuted by one machine beyond 3 columns. The
walk on each leg from the window's start to the twin is listed in full.

T1. The law in the rows' terms: "a column n of the window is a twin column iff for every row p the
columns since its last left strike are neither 0 nor p - h_p." PROVED (`twin_cell_iff`); the run is
its check: 0 exceptions predicted over every column of every window.

If one of W1 to W3 shows a law (a share of 0 or 1 where chance gives neither), its mechanism is the
next node and its proof goes to the kernel this session.

## 3. Part 2, results

Script `work/S/session67.py` (output `s67_walk.json`), follow-up `work/S/session67b.py`. Inside each
window every stop was checked against a primality test: 0 differences. Twins in the windows: 3, 5, 8,
11, 16, 17, 22, 30 on q = 5, 7, 11, 13, 17, 19, 23, 29 (112 in all, 104 gaps).

### 3.1 The mechanism

Each row p strikes the two legs in pairs: the right cell at the column R_p and the left cell at
R_p + h_p (`shift_law`), once in every p columns. In the row's own coordinate, the columns since its
last left strike d_L, the row strikes the left cell at d_L = 0 and the right cell at d_L = p - h_p;
the other p - 2 values of d_L leave both cells open (`twin_cell_iff`). The two legs meet, a twin column,
exactly where every row sits at one of its p - 2 free values at once. Check of this law over every
column with both cells in a window: 0 exceptions in 412 columns.

Row 5 (h_5 = 2) has the free values d_L in {1, 2, 4}, and these are the columns n = 2, 3, 0 (mod 5).
Its two strikes sit at d_L = 0 (left) and d_L = 3 (right), so every free value has a struck cell next
to it: d_L = 4 (n = 0) has the right strike one column back and the left strike one column on; d_L = 1
(n = 2) has the left strike one column back; d_L = 2 (n = 3) has the right strike one column on
(`twin_neighbour_five`). Row 5 is the gear that fixes the steps around a twin. The rows from 7 on have
p - 2 >= 5 free values and only four cells next to their two strikes, so none of them reaches every
twin.

In step terms (q = 29, the steps of each leg into and out of each twin, columns to the previous and
next stop of that leg): at t = 0 (mod 5) the right step in is at least 2 on 10 of 10 twins and the left
step out at least 2 on 10 of 10; at t = 2 the left step in at least 2 on 11 of 11 (one twin has no
earlier left stop in the window); at t = 3 the right step out at least 2 on 8 of 8.

The first twin above q (F1) on each machine, with the walk on each leg from the window's start:

| q | window's first column | first twin column | the walk before it |
|---|---|---|---|
| 5 | 1 | 2 (11, 13) | right 7 stop |
| 7 | 2 | 2 (11, 13) | none |
| 11 | 2 | 3 (17, 19) | right 13 stop |
| 13 | 3 | 3 (17, 19) | none |
| 17 | 3 | 5 (29, 31) | right 19 stop, 25 (row 5); left 23 stop |
| 19 | 4 | 5 (29, 31) | right 25 (row 5); left 23 stop |
| 23 | 4 | 5 (29, 31) | right 25 (row 5) |
| 29 | 5 | 7 (41, 43) | right 31 stop, 37 stop; left 35 (rows 5, 7) |

Column 5 = 0 (mod 5): row 5 holds the right cell before it (25) and the left cell after it (35).
Column 7 = 2 (mod 5): row 5 holds the left cell before it (35, with row 7). Column 2 = 2: the left cell
before it is 5 itself; column 3 = 3: the right cell after it is 25.

### 3.2 The results against the pre-registration

| statement | result |
|---|---|
| W1: the legs have equal stops between consecutive twins | FALSE AS STATED. q = 5, the twin columns 3 and 5: column 4 has the left stop 23 and the right cell 25 (row 5) blocked. Equal in 49 of 104 gaps (0.471); \|#L - #R\| <= 3 in 104 of 104 |
| W2: every gap has a stop on each leg | FALSE AS STATED (same instance). Holds in 36 of 104 |
| W3: stops alternate between the legs inside a gap | FALSE AS STATED. q = 7, the twin columns 7 and 10: the left stops 47 and 53 at the columns 8 and 9 (49 row 7, 55 row 5). Holds in 12 of 53 gaps with two or more stops (0.226) |
| B1: the shifted strike is a blocked cell, never at a twin column | 0 exceptions on 484 row-cell pairs (460 in the window and blocked, 24 outside the window, 0 at a twin column) |
| B2: the brief's column is never struck by the same row | 0 exceptions; PROVED (`back_column_free`, `fore_column_free`): that column is free of the row on both legs |
| B2: the status there follows the window | FALSE AS STATED. q = 29, from the right cells: twin share 28 of 96 (0.292) against 0.207 in the window. From the left cells: 22 of 94 (0.234) |
| B3: a blocked cell in a gap is blocked by one row | FALSE AS STATED. q = 7: 35 = 5 * 7 at column 6. One row: 1.0, 0.75, 0.786, 0.682, 0.675, 0.596, 0.651, 0.660 |
| A1: row 5 at the neighbours of every twin column | 0 exceptions in 112; PROVED (`twin_neighbour_five`). Classes t = 0, 2, 3 (mod 5): 39, 43, 30 (0.348, 0.384, 0.268) |
| A2: both cells of a neighbour column are stops only before t = 3 or after t = 2 | 0 exceptions; PROVED (`quad_class_five`). The columns: (2, 3) 11, 13, 17, 19; (17, 18) 101 to 109; (32, 33) 191 to 199; (137, 138) 821 to 829 |
| A3: the rows of the blocked neighbour cells | row 5 on 147 of 244 cells (0.602), row 7 on 70 (0.287); on q = 29, 40 and 22 of 74 |
| F1: the first twin within 3 columns of the window's start | held: offsets 1, 0, 1, 0, 2, 1, 1, 2 |
| T1: twin column iff every row has d_L outside {0, p - h_p} | 0 exceptions in 412 columns; PROVED (`twin_cell_iff`) |

The brief's column (B2) explained: from a right cell that row p strikes at n, the column n - h_p is
d_L = -2h_p (mod p) from the row's left strike; from a left cell at n, the column n + h_p is d_L = h_p.
Both values are free of the row, so the column is open to p on both legs, and its twin share is the
window's twin share with the row p removed. Row 5 blocks most of the cells, and with it removed the
twin share rises by the factor 5/3 on that row. The rise is the wheel's own conditional share on one
row.

The gap words, q = 29 (the window holds those of the smaller machines):
`LL R RLLR - L0RL 0 RRLL 0 - 0R0R L 0LLL R 0L0R L0RR0 LLRRRLLRLR0 0 RLLR L0LRLRLL0 00RR0LL R0LL RR 0R0 LL
0RLLR0LR0LRRRLRRLRL0R0L0 0 - 0L0R L0R`. By the column's class mod 5: an L never at n = 1 and an R never
at n = 4 (row 5's two strikes; 0 exceptions on q = 29: n = 1 gives R 18, 0 10; n = 4 gives L 18, 0 10).
The other classes carry both letters: n = 0: L 8, R 6, 0 4; n = 2: L 6, R 7, 0 4; n = 3: L 10, R 8, 0 2.

### 3.3 Scorecard

| prediction | by | result |
|---|---|---|
| W1 FALSE AS STATED | mine | held (q = 5, columns 3 to 5) |
| W1: equal in 15 to 45 per cent of the gaps | mine | refuted (0.471) |
| W1: \|#L - #R\| <= 3 in 90 per cent | mine | held (104 of 104) |
| W2 FALSE AS STATED, on the machine 5 | mine | held |
| W3: alternation in 30 to 60 per cent | mine | refuted (0.226) |
| B1: 0 exceptions | mine | held (484 pairs) |
| B2: never struck by the same row | mine | held; PROVED |
| B2: stop and twin shares within 0.10 and 0.05 of the window | mine | refuted (q = 29, twin 0.292 against 0.207) |
| B3: one row on 80 per cent of the blocked cells | mine | refuted on q >= 7 (0.596 to 0.786) |
| A1: 0 exceptions; classes 0.2 to 0.45 each | mine | held (0 of 112; 0.348, 0.384, 0.268) |
| A2: 0 exceptions, at most 3 per machine | mine | held (3 on q = 29) |
| A3: row 5 at 40 per cent, row 7 at 15 per cent | mine | held (0.602, 0.287) |
| F1: within 3 columns on all eight machines | mine | held (at most 2) |
| T1: 0 exceptions | mine | held (412 columns) |
| the shifted strike lies h_p columns along, at n - h_p from the right leg | owner | FALSE AS STATED (row 5, column 4: 25 struck, 11 open); the shift is n + h_p |
| the left leg is built with the mirror under the same rules as the right | owner | held: `leg_walk`, one proof with the side as parameter |

### 3.4 The laws, in the parts' own terms

1. Row p, in the coordinate d_L (columns since its last left strike), strikes the left cell at
   d_L = 0 and the right cell at d_L = p - h_p; a column is a twin column iff every row is at a free
   value. PROVED, `twin_cell_iff`; 0 exceptions in 412 columns.
2. The pair shift: row p strikes the right cell at n iff the left cell at n + h_p. PROVED,
   `shift_law`; 0 exceptions in 484 pairs.
3. Row 5's free values {1, 2, 4} each sit next to one of its two strikes, so every twin column has a
   cell struck by row 5 in the column before or after: at d_L(5) = 4 both (right before, left after),
   at d_L(5) = 1 the left before, at d_L(5) = 2 the right after. PROVED, `twin_neighbour_five`; 0
   exceptions in 112 twins. Two neighbouring twin columns stand at d_L(5) = 1, 2. PROVED,
   `quad_class_five`.
4. The columns h_p back from a right strike and h_p on from a left strike (d_L = -2h_p and h_p) are
   free of row p on both legs. PROVED, `back_column_free`, `fore_column_free`.

Prior art (one line): the classes of admissible prime constellations (the wheel; Hardy and Littlewood
for the counts).

## 4. Kernel and audit

`MirrorLegs` (C:/dev/primes/proofs/MirrorLegs.lean): 26 theorems, compiled alone with one thread in
20 s, 0 errors, 0 warnings, olean written (and the olean of its import `LeftPrimeWalk`, 12 s). Axiom
audit (`work/S/session67_axioms.txt`): 26 of 26 printed, 0 sorryAx; 19 on propext, Classical.choice,
Quot.sound; 7 on propext, Quot.sound (`leg_pos`, `leg_mono`, `shift_law`, `shift_minus_false`,
`twin_neighbour_five`, `not_dvd_small`, `quad_class_five`). The file is not a line S file and is not
in `LineSAxioms`.

## 5. The ledger of line S, sessions 50 to 67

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

FALSE AS STATED this session: "row p strikes the right leg at n exactly when it strikes the left leg at
n - h_p" (row 5, column 4: 25 struck, 11 open); W1 "equal stops on the legs between consecutive twins"
(q = 5, the twin columns 3 and 5: 23 a stop, 25 blocked); W2 "a stop on each leg in every gap" (the
same); W3 "the stops alternate inside a gap" (q = 7, the twin columns 7 and 10: the left stops 47, 53);
B2 "the cell at the brief's column follows the window's shares" (q = 29: twin 0.292 against 0.207);
B3 "one row per blocked cell" (q = 7: 35 = 5 * 7).

Written only after this session: as after session 66.

## 6. Where line S stands

PROVED in the kernel, added this session: the mirror walk on both legs with one set of rules
(`MirrorLegs.leg_walk`), the landing of a leg as a prime of that leg in the window (`lands_iff_prime`),
one leg's landing by Bertrand, both legs' landing for 5 <= q < 788537; the pair shift of a row across the
legs; the twin column in the rows' coordinate d_L; row 5's hold on the neighbours of every twin.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN.

The side line stands at (e) for every q >= 5, one goal per leg: the leg e holds a prime in
(q, (q + 1)^2). OPEN on both legs. Bertrand lands the leg of the prime in (q, 2q]; the other leg has no
construction.

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked). The rigid test of session 66 waits.

## 7. Next test

The right leg's landing from a row construction. For x <= q the number x^2 + x + 1 lies below
(q + 1)^2 and each of its prime factors is 3 or lies on the right leg (it divides x^3 - 1 with x of
order 3). So the right leg lands at q as soon as one x <= q has a prime factor of x^2 + x + 1 above q;
the candidate is x = q, where q^2 + q + 1 < (q + 1)^2 needs three prime factors (with 3 at most once)
to have none above q. Pre-register: on every prime q from 5 to 10^6, whether q^2 + q + 1 has a prime
factor above q; prediction: yes on every q, with the smallest such factor recorded against q; refuted by
one q; child if refuted: the least x <= q that does. Kernel alongside, if it holds: the factor law of
x^2 + x + 1 (each prime factor is 3 or 1 mod 6), and the landing of the right leg from it. The left leg:
the same search for a left-leg construction below (q + 1)^2, through the left leg's factor step (a left
number below (q + 1)^2 with no left row as a factor has a left prime factor above q).
