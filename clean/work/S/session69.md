# Session 69: after rigidity, the non-rigid deaths, and the rigid window in one theorem

Line S, main line.

## 0. Check and direction

The owner's check of session 68: 0 differences. MirrorLegs and LineSK29Move were rebuilt alone from proofs/ with one
thread: 0 errors, 0 warnings. The owner's own #print axioms over the 27 MirrorLegs and 9 K29 theorems printed 36,
with 0 sorryAx: 29 on the three axioms, 7 on propext and Quot.sound. Part 1 was re-run with the owner's own enumeration code:
- 5..19 and 5..23, every tuple of every class: the tuples with a rigid point are identical row by row to
  s68_rigid_19.npz and s68_rigid_23.npz (3 and 28); the largest run end per class equals c*; the e - r0
  histograms are equal.
- 5..29: each of the 60 tuples recomputed alone, 0 mismatches in e or r0.
- The largest instance (6, 4, 5, 4, 3, 5, 23), class 2, r0 = 36, e = 43, with its pins and the strikes 38 (17A),
  40 (13B), 41 (7A, 19A, 11B), as written.

Recorded by the owner's direction:
- Step 6 of session 68 section 4: the route needs c*(q) < q + f_2m(q); c* is already above q on all three machines;
  this is FW. The ratios 0.42, 0.61, 0.69 are not used as a trend.
- The copy at some k p (59 of 59) is the residue repeat: the row p strikes x iff x is congruent mod p to its pin of
  that class. Its only content is whether some x - k p is a fixed column of E_r0. Recorded as computed, with no
  further test.
- The run on 5..29 by pin covers is not made: a further machine for the same statement does not decide between
  mechanisms.

Setup as in session 68 (section 0 there):
- The row 5 sits at its class a; a column n is fixed when (n + a) mod 5 is not 1 or 4.
- The free row p at the phase u strikes n iff n = u (class A) or n = u + h_p (class B) mod p, with h_p = 3^-1 mod p.
- The run end e is the first fixed column the tuple leaves open.
- E_r is the set of fixed columns <= r. A pin is a column of E_r struck by one free row only.
- The rigid point r0 is the first fixed column at which every free row has a pin in each class.

The kernel's two classes in the Python convention: the kernel's phase f strikes x iff p | 6(f + x) - 1 or
p | 6(f + x) + 1. With u = -6^-1 - f (mod p), class A (x = u) is the kernel's + class (p | 6(f + x) + 1) and
class B (x = u + h) is the kernel's - class. The kernel's moves f - h (pins all in the - class) and f + h (pins all
in the + class) are the Python moves u + h (pins all in class B) and u - h (pins all in class A).

## 1. Pre-registration (written before the runs)

### Part 1, on the 91 tuples with a rigid point (s68_rigid_{19,23,29}.npz; no new enumeration)

Notation, per tuple:
- A = the number of struck fixed columns x with r0 < x < e.
- D = |E_r0| minus the number of pins: the columns of E_r0 struck by two or more rows.
- R2 = the number of rows p both of whose classes have a strike in E_r0 within p columns of r0, i.e. at a fixed
  column y with r0 - p < y <= r0.

T1. Statement: A <= D for every tuple with a rigid point.
- Prediction: holds on 5..19 and 5..23 with 0 exceptions, at most 3 exceptions on 5..29.
- Refuted by one tuple with A > D. The tuples with the largest A, and every exception, are listed with both sides:
  the struck columns after r0 with their rows, and the multiply struck columns of E_r0 with their rows.
- Child if it holds: a written injective map from the struck columns after r0 into the multiply struck columns of
  E_r0.

T2. Statement: A <= R2 for every tuple with a rigid point.
- Prediction: holds on all three machines, 0 exceptions.
- Refuted by one tuple with A > R2. Listed as for T1: the struck columns after r0, and the rows counted in R2 with
  their last strike of each class in E_r0.
- Child if it holds: a written map from each struck column after r0 to a distinct row of R2.

### Part 2, the deaths that are not rigid (5..19, 5..23, 5..29)

Every tuple with e >= c* - 2 in its class is enumerated by a cover search over the fixed columns below c* - 2. The
gate is the count with e = c* per class, which must equal the alive count of session 65 at c*, and the tuples with a rigid point and
e >= c* - 2 must be exactly the matching rows of s68_rigid_{q}.npz.

For each tuple, its kind: rigid (a rigid point r0 < e) or not. For each non-rigid tuple, over E = the fixed columns
below e:
- every row whose pins all lie in one class (zero pins counts as both);
- its neighbour phase: u - h when the pins are all in class A, u + h when they are all in class B;
- the neighbour's run end e'.

N1. Statement: "a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end", e' >= e.
- Prediction: 0 exceptions on all three machines. This is forced by `one_class_neighbour` with E = the fixed
  columns below e: the neighbour strikes all of E, so its first open fixed column is at e or later.
- Refuted by one neighbour with e' < e, which would also refute the kernel statement as mapped here (a mapping
  error).

N2. The measured content: the share of neighbours with e' > e. The neighbour strikes e iff e is congruent mod p to
the new residue of the moved row: u - h after an A-move, u + 2h after a B-move.
- Prediction: the share is 0 at e = c*, forced by the class death (no tuple passes c*, `dies_ends`). At e = c* - 1
  and c* - 2 it lies between 2 and 15 per cent.
- Refuted outside that range.

N3. Kinds.
- Prediction: the share of rigid tuples among those with e >= c* - 2 is below 2 per cent on 5..19. On 5..23 and
  5..29 it is 100 per cent at e = c* (session 65) and below 50 per cent at e = c* - 1 and c* - 2.
- Refuted outside.

### Part 3, the kernel

One theorem from `rigid_run`, `dies_ends` and `pins_card`. Hypotheses:
- the tuple is valid;
- every row has a pin in each class over E = the fixed columns <= r;
- the class dies at c over its window E_c.

Conclusions:
- every column x is open iff x is congruent to no pin modulo its row;
- the tuple does not strike all of E_c and c (its run ends at c or before);
- 2m <= |E|;
- every t with fewer than 2m fixed columns <= t lies below r, so r is at least the 2m-th fixed column.

## 2. Part 1, results: after rigidity

Script `work/S/session69.py`, reading s68_rigid_{19,23,29}.npz (3, 28, 60 tuples).

### 2.1 Mechanism

At r0 the pins fix each row's two residues mod p (`rigid_phase_unique`). A fixed column x after r0 is struck iff it
is congruent to one of them (`rigid_run`).

D counts the columns of E_r0 that two or more rows strike. There are few of them (1 to 4), because rigidity is a near
partition. Their positions say nothing about the columns after r0: those are struck by the residue repeats of
whichever rows have a residue there, pins or not. A struck column after r0 does not reuse a doubly struck column of
E_r0. So D and A are separate counts.

R2 counts the rows whose last strikes of both classes before r0 lie in (r0 - p, r0] at fixed columns. Their next
strikes in both classes come at y + p. In the largest instance these rows (11, 23, 29) are mostly not the rows that
strike after r0 (17, 13, 7, 11, 19). The rows that strike after r0 are those whose residue falls on the next fixed
columns. A row is left out of R2 when one of its last two residue columns before r0 is not fixed. For example, row
17 of the largest instance: its last B column 27 has (27 + 2) mod 5 = 4, so it is not fixed.

### 2.2 Results against the pre-registration

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| tuples with a rigid point | 3 | 28 | 60 |
| A (struck fixed columns after r0) | 0: 3 | 0: 21, 1: 4, 2: 3 | 0: 35, 1: 14, 2: 10, 3: 1 |
| D (columns of E_r0 struck twice or more) | 1: 3 | 1: 5, 2: 17, 3: 6 | 1: 10, 2: 11, 3: 26, 4: 13 |
| R2 | 2: 2, 3: 1 | 1: 4, 3: 14, 4: 5, 5: 5 | 1: 1, 2: 10, 3: 22, 4: 23, 5: 4 |
| T1 exceptions (A > D) | 0 | 1 | 4 |
| T2 exceptions (A > R2) | 0 | 0 | 0 |
| least R2 - A | 2 | 1 | 0 |

T1 "A <= D for every tuple with a rigid point": FALSE AS STATED. The refuting instance is 5..23, class 2, the
tuple (4, 8, 10, 3, 2, 5) on the rows 7..23:
- r0 = 26, e = 31, |E_r0| = 16.
- After r0: 28 is struck by row 23 in class A, and 30 by rows 7 (B) and 11 (A). A = 2.
- The only column of E_r0 struck twice or more is 23 (7B, 11B, 13A). D = 1.

On 5..29 there are four exceptions, each with A = 2 and D = 1:
- class 3, (1, 1, 6, 8, 10, 1, 7): r0 = 25, e = 30; after r0: 27 (7B, 11B) and 29 (7A, 19A); doubly struck: 15
  (7A, 13B);
- class 3, (6, 3, 10, 9, 11, 17, 12): r0 = 30, e = 35; after r0: 32 (7B, 13B, 17B) and 34 (7A); doubly struck: 25
  (7B, 11A, 23B);
- class 4, (0, 0, 5, 7, 9, 0, 6) and (5, 2, 9, 8, 10, 16, 11): the same two patterns, one column earlier.

The prediction (0 exceptions on 5..23, at most 3 on 5..29) was refuted.

T2 "A <= R2 for every tuple with a rigid point": MEASURED on the 91 tuples of 5..19, 5..23, 5..29, 0 exceptions.
The prediction held. The largest instance meets it with equality:
- class 2, (6, 4, 5, 4, 3, 5, 23): A = 3, the columns 38 (17A), 40 (13B), 41 (7A, 11B, 19A).
- R2 = 3: the rows 11 (last A 26, last B 30), 23 (28, 36), 29 (23, 33).

### 2.3 The written map for T2, step by step

1. PROVED (`twin_hit_shift`, K28). A struck column x after r0 is struck by a row p in a class. Every column
   congruent to x mod p is struck by that row in that class. This is the residue repeat.
2. MEASURED. The struck columns after r0 have distinct striking rows (a system of distinct representatives): 3 of
   3, 28 of 28, 60 of 60.
3. FALSE AS STATED, the first step that does not go through: "the distinct striking rows can be chosen inside R2".
   - It holds in 1 of the 7 tuples with A >= 1 on 5..23 and in 9 of the 25 on 5..29.
   - The refuting instance is the largest one: 38 is struck by row 17 alone, and 17 is not in R2 (its last B column
     before r0 is 27, which is not fixed).
   - T2 holds there only as a count: three rows of R2, three struck columns, and the two sets of rows differ.

So T2 stands MEASURED with no map; its mechanism is OPEN. Nothing from Part 1 goes to the kernel this session.

## 3. Part 2, results: the deaths that are not rigid

Script `work/S/session69b.py`: a cover search over the fixed columns below c* - 2, then the kind of each tuple, its
one-class rows, their neighbours and the neighbours' run ends.

Gates, all held:
- per class, the count with e >= c* - 2 equals the alive count of session 65 at the first fixed column >= c* - 2:
  63, 63, 154, 186, 186; 9, 9, 22, 9, 9; 1, 1, 2, 2, 2;
- the count with e = c* equals the session 65 count at c* (255 on 5..19 in all; 11; 5);
- the tuples with a rigid point equal the rows of s68_rigid_{q}.npz with e >= c* - 2;
- the largest e per class is c*.

### 3.1 Mechanism

A non-rigid tuple has, over E = the fixed columns below e, a row whose pins all lie in one class (or no pins).
Moving that row to its neighbour phase keeps every pin struck: u - h after class A pins, u + h after class B pins
(`one_class_move`). The row's other strikes in E were already struck by other rows. So the neighbour strikes all of
E, and its end e' is at e or later.

The neighbour's one new strike class sits at the residue u - h (after an A-move) or u + 2h (after a B-move). This
class is the column it can strike that the tuple leaves open. The neighbour passes e iff e is congruent to that new
residue mod p (checked by assertion at every move).

When it passes e, it runs on to the next fixed column. On 5..19 that column is always c*, because c* - 1 is not
fixed in any class. On 5..23 it is also c* in every one of the 5 cases. At c* the neighbour stops, by the class
death. So every neighbour that passes e ends at exactly c*: e' - e is 0 or c* - e.

Example (5..19, class 0, c* = 25): the tuple (3, 2, 5, 12, 7) on the rows 7, 11, 13, 17, 19.
- Its end is e = 23.
- Row 17 (phase 12, h = 6) has its one pin in class A, at 12.
- The move to 12 - 6 = 6 keeps 12 struck (now in class B). The new class A strikes 6, 23, 40.
- So the neighbour (3, 2, 5, 6, 7) strikes 23 and runs to 25 = c*.

At the death no row is free of pins: every row of every tuple alive at c* has a pin, and each phase of the row
on c* misses one of them. PROVED this session (`death_row_pinned`).
- The reason: a row with no pin could move onto c* and keep E struck, which `death_iff_pins` excludes.
- The data agree: at e = c* on 5..19, all 662 moves come from rows with pins. At e = c* - 2, 66 rows have no pin
  and give 132 moves.

### 3.2 Results against the pre-registration

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| e = c*: rigid / not | 1 / 254 | 11 / 0 | 5 / 0 |
| e = c* - 1: rigid / not | none (c* - 1 not fixed) | 6 / 10 | 0 / 0 (corrected in session 70: c* - 1 is fixed in classes 0 and 1, at 42 and 41, and is not fixed in classes 2, 3, 4; no tuple ends at c* - 1, since the one tuple alive there strikes it with row 13 in class A, at its pin) |
| e = c* - 2: rigid / not | 2 / 395 | 6 / 25 | 3 / 0 |
| one-class moves at e = c* (e' > e) | 662 (0) | none | none |
| at e = c* - 1 | none | 12 (0) | none |
| at e = c* - 2 | 1119 (115; 12 of 132 from rows with no pin) | 35 (5) | none |
| N1 exceptions (e' < e) | 0 | 0 | 0 |

N1 "a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end":
- PROVED by `one_class_neighbour`, applied with E = the fixed columns below e.
- MEASURED with 0 exceptions in 1781 moves on 5..19 and 47 on 5..23. On 5..29 there are no non-rigid tuples with
  e >= c* - 2.

N2, the share of neighbours that pass e:
- at e = c*: 0 of 662, forced by the death (held);
- at e = c* - 2: 115 of 1119 = 0.103 on 5..19 and 5 of 35 = 0.143 on 5..23 (held);
- at e = c* - 1 on 5..23: 0 of 12, outside the predicted 2 to 15 per cent, so the prediction is refuted there.

N3, the share of rigid tuples:
- 5..19: 3 of 652 = 0.46 per cent (held);
- 5..23: 100 per cent at c*, 6 of 16 at c* - 1 and 6 of 31 at c* - 2 (held);
- 5..29: 3 of 3 at c* - 2, which refutes "below 50 per cent" there.
- On 5..29 every tuple with e >= c* - 2 is rigid (8 tuples).

## 4. Part 3, the kernel: `LineSK30Window`

`C:/dev/primes/proofs/LineSK30Window.lean` imports `LineSK29Move` and holds 3 theorems. It compiled alone with one
thread in 24.6 s, with 0 errors and 0 warnings, on the first pass; the olean is written.

- `rigid_window`: section 4, steps 1 to 4, of session 68 as one theorem. PROVED, from `rigid_run`, `dies_ends` and
  `pins_card`.
  - Hypotheses: a valid tuple of m twin rows; each row has a pin in each class over E = {x in Fx | x <= r}; the
    class dies at c over its window E_c.
  - Conclusions: (1) a column is open iff it is congruent to no pin modulo its row; (2) the tuple does not strike
    all of E_c and c, so its run ends at c or before; (3) 2m <= |E|; (4) every t with fewer than 2m columns of Fx at
    or below it lies below r, so r is at least the 2m-th fixed column.
  - The proof needs no hypothesis that the tuple is alive on E: the pins (columns open to the other rows) and the
    death carry it.
- `death_row_pinned`: at a class death, every row of every valid tuple alive on E has a pin in E. For every phase
  u' < p of that row on c, some pin is missed by u'. PROVED.
- `twin_phase_on`: for a prime p >= 5 every column has a phase of the twin row that strikes it
  (u = 6^-1 - c in ZMod p). PROVED.

Audit (`work/S/session69_axioms.txt`; LineSAxioms regenerated with K30): 449 theorems in 33 files, all 449 printed,
0 errors, 0 sorryAx.
- 423 depend on propext, Classical.choice and Quot.sound, 17 on propext and Quot.sound, 9 on propext alone.
- The 3 theorems of K30 are among the 423.

## 5. The ledger of line S, sessions 50 to 69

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

FALSE AS STATED this session:
- T1, "A <= D for every tuple with a rigid point". The refuting instance is 5..23, class 2, (4, 8, 10, 3, 2, 5),
  with A = 2 and D = 1. There are 4 more on 5..29.
- Step 3 of the T2 map, "the distinct striking rows of the columns after r0 can be chosen inside R2". The refuting
  instance is 5..29, class 2, (6, 4, 5, 4, 3, 5, 23): column 38 is struck by row 17 alone, and 17 is not in R2.
- N2 at e = c* - 1 (0 of 12 on 5..23, against the predicted 2 to 15 per cent).
- N3 on 5..29 (3 of 3 rigid at c* - 2, against the predicted below 50 per cent).

Written only after this session: e - r <= c* - f_2m is now in the kernel (`rigid_window`), so nothing from sessions
66 to 68 remains written only.

## 6. Where line S stands

PROVED in the kernel, added this session:
- the window of a rigid tuple in one theorem;
- every row is pinned at a class death;
- every column has a phase on it.

The kernel holds 449 theorems in 33 files, on the axioms propext, Classical.choice and Quot.sound or fewer.

The twin line stands at FW(q). It is needed at one L <= W with P (1 - d)^L < 2. OPEN.

The rigid tuples:
- MEASURED: a tuple rigid at r ends its run before r + q, with A <= 3 and A <= R2 on the three machines.
- PROVED: e - r <= c* - f_2m. The route through c* is FW (session 68, step 6).
- OPEN: the mechanism of A <= R2 (no map: section 2.3), and e - r < q for every q.

The deaths:
- at c* every row of every alive tuple is pinned (PROVED);
- every non-rigid tuple has an alive one-row neighbour whose run ends at or after its own (PROVED);
- a neighbour passes e only through its new residue, and then ends at c* (MEASURED).

The tuples alive at c* are closed under one-class moves. A neighbour of an alive tuple strikes E and cannot strike
c*, so it is alive at c* as well. The rigid tuples are isolated in that set (`rigid_isolated`).

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked).

## 7. Next test

The one-class move graph on the tuples with e >= c* - 2, on 5..19, 5..23 and 5..29. The vertices are the tuples;
the edges are the one-class moves of section 3. Pre-register first, with the prediction and the refuting instance:
- the components, their sizes and their run ends;
- the statement "every component that holds a tuple with e = c* lies entirely at e = c*" (forced by closure: a
  check of the mapping);
- the statement "every non-rigid tuple with e = c* - 2 is joined by a path of one-class moves to a tuple with
  e = c*", with its exception count.

The mechanism to report: along a path, which row moves, and at which move the new residue lands on e.
