# Session 68: tuples rigid at a column, and where their runs end

Line S, main line: the rigid tuples of session 66. The mirror legs are recorded.

## 0. Check and direction

The owner's check of session 67: 0 differences (MirrorLegs alone in 15 s, 0 errors, 0 warnings; 26 theorems,
0 sorryAx, 19 on the three axioms, 7 on propext and Quot.sound; the two prime chains recomputed). The shift
correction stands.

The side line, by the owner's direction:
- (e) for every q is prior art (Breusch 1932: a prime in each class mod 3 in (n, 2n] for n >= 7; 2q < (q + 1)^2).
  It goes into MirrorLegs as a hypothesis, `LegsLand`, with one theorem `leg_walk_lands`; in the ledger (e) is KH
  with `LegsLand`, and K for q < 788537. MirrorLegs joins the axiom audit.
- The next test of session 67 (q^2 + q + 1 with a prime factor above q) is FALSE AS STATED on the owner's check:
  q = 67 gives 4557 = 3 * 7^2 * 31; 494 primes q < 20,000 are like it. Not run.
- The walk steps of the twins at q <= 29 are row 5's wheel and the admissible patterns; recorded as computed.

Setup (as in sessions 65 and 66). Machines 5..19, 5..23, 5..29. The row 5 is fixed at its class a in
{0, 1, 2, 3, 4}; a column n is fixed when (n + a) mod 5 is not 1 or 4. The free rows are the primes 7..q; a tuple
is a phase u_p in [0, p) for each; the row p strikes n iff n = u_p or u_p + h_p (mod p), class A and class B, with
h_p = 3^-1 mod p. The run of a tuple: the fixed columns 1, 2, ... all struck; its run end e is the first fixed
column it leaves open. The tuple is alive at a fixed column r when r < e. A pin over the window E_r (the fixed
columns at most r) is a column of E_r struck by one free row only; the tuple is rigid at r when every free row has
a pin in each class over E_r. Pins persist as r grows (`pin_persist`), so a tuple is rigid at every alive r from
its rigid point r0 on, the first fixed column at which it is rigid.

## 1. Pre-registration (written before the run)

Every tuple of every class on the three machines is enumerated; for each, its run end e and its rigid point r0
(if it is rigid at some r < e).

S1. Statement: "a tuple alive and rigid at a fixed column r ends its run before r + q", that is e < r + q for every
r with r0 <= r < e. The worst r is r0, so the statement is e - r0 < q for every tuple with a rigid point.
Prediction: holds on all three machines, 0 exceptions; the largest e - r0 at most q/2 (9, 11, 14). Refuted by one
tuple with e - r0 >= q; the largest values are listed with the tuple and its pins either way. Child if refuted:
the row whose strikes carry the run past r0 + q, and the class of each of its strikes there.

S2. The share of tuples with a rigid point (rigid before their run ends), per machine: prediction between 0.01 and
5 per cent of all tuples. Refuted outside.

S3. The distribution of e - r0: prediction: its mode is at most 3 on every machine (the tuples alive at c* had
2 to 7). Refuted by a mode above 3.

S4. The mechanism of the end (from `rigid_run`): at e every row misses e, so e is congruent to no pin of any row;
every fixed column between r0 and e is struck, each by some row at one of its two pin residues. Recorded for the
tuples with the largest e - r0: which rows strike the columns r0 + 1 .. e - 1, and for each strike the distance
back to the nearest pin of the same row in the same class (a multiple of p). Prediction: every strike after r0
lies exactly p columns after a column of E_r0 struck by the same row in the same class, for at least 90 per cent
of the strikes. Refuted below 90 per cent.

S5. The tuples alive at c* (session 66, 17 rigid ones) are among the S1 tuples with e = c*; gate: their rigid
points 21; 28..32; 36..40 are reproduced.

## 2. Part 1, results

Script `work/S/session68.py` (every tuple of every class, numpy, one column at a time; output
`s68_rigid_{q}.npz` with the phases, e, r0 and class of every tuple with a rigid point), follow-up
`work/S/session68b.py` (pins, the strikes after r0). Gate: on all 15 classes the largest run end equals c* of
session 65 (25, 24, 23, 22, 21; 33, 32, 33, 34, 33; 43, 42, 43, 42, 41); the tuples with a rigid point and
e = c* are the 17 rigid tuples of session 66 with their rigid points (21; 28 to 32; 36, 38, 39, 39, 40).

### 2.1 The mechanism

A tuple is rigid at r0 when the last of its 2m row-classes gets its pin; r0 itself is that pin (a column struck by
one row alone). From r0 on the phases are fixed by the pins (`rigid_phase_unique`), and the run end is the first
fixed column after r0 congruent to no pin of any row modulo that row (`rigid_run`). Rigidity is a near partition:
at r0 the pins are 80 to 95 per cent of E_r0, so E_r0 is covered almost once. Every strike on a fixed column x
after r0 is the copy, k p columns on, of a strike of the same row in the same class on a column of E_r0 (59 of 59
on 5..29, 11 of 11 on 5..23); that earlier column is a pin in 45 of 59 and 10 of 11. The copies of a near
partition reach at most three further fixed columns: the run ends at the next fixed column after r0 in 59 of the
91 tuples, and after 1, 2 or 3 more struck fixed columns in the rest.

The largest instance, 5..29, class 2, the tuple (6, 4, 5, 4, 3, 5, 23) for the rows 7, 11, 13, 17, 19, 23, 29:
rigid at 36 (the pin 36 of row 23 completes it), pins 7: 6, 11, 20, 25; 11: 8, 15, 26, 30; 13: 1, 31; 17: 10, 21;
19: 3, 16, 35; 23: 28, 36; 29: 23, 33. After 36 the fixed columns are 38, 40, 41, 43. Row 17 strikes 38 (class A,
the copy of its pin 21); row 13 strikes 40 (class B, three periods after its pin 1); rows 7, 11, 19 strike 41
(copies of the pins 20, 30, 3). No row reaches 43: 43 is congruent to no pin, and e = 43 = c*. e - r0 = 7.

On 5..23 the largest, e - r0 = 5 (three tuples), e.g. class 2, (4, 8, 10, 3, 2, 5): rigid at 26, row 23 strikes 28
(the copy of its pin 5), rows 7 and 11 strike 30 (the copies of 23 and of the pin 8), e = 31. On 5..19 all three
tuples end at the next fixed column (e - r0 = 1, 1, 2).

### 2.2 Results against the pre-registration

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| tuples | 1,616,615 | 37,182,145 | 1,078,282,205 |
| with a rigid point | 3 | 28 | 60 |
| e - r0, counts | 1: 2, 2: 1 | 1: 5, 2: 16, 3: 2, 4: 2, 5: 3 | 1: 6, 2: 29, 3: 9, 4: 5, 5: 10, 7: 1 |
| largest e - r0 (in units of q) | 2 (0.105) | 5 (0.217) | 7 (0.241) |
| e - r0 >= q | 0 | 0 | 0 |
| struck fixed columns after r0 | 0: 3 | 0: 21, 1: 4, 2: 3 | 0: 35, 1: 14, 2: 10, 3: 1 |
| earliest r0 (|E_r0|, 2m) | 21 (13, 10) | 26 (16, 12) | 24 (15, 14) |
| r0 / c*, least | 0.875 | 0.788 | 0.571 |
| pins / |E_r0| | 0.923 | 0.833 to 0.941 | 0.800 to 0.952 |
| c* - f_2m by class | 8, 8, 7, 5, 5 | 13, 13, 13, 14, 14 | 20, 20, 20, 18, 18 |

S1 "a tuple alive and rigid at a fixed column r ends its run before r + q": MEASURED on 5..19, 5..23, 5..29, every
tuple of every class, 0 exceptions (91 tuples with a rigid point; the largest e - r0 is 2, 5, 7). The prediction
(largest at most q/2) held.

S2 the share with a rigid point between 0.01 and 5 per cent: refuted. The shares are 1.9e-6, 7.5e-7, 5.6e-8.

S3 the mode of e - r0 at most 3: held (1, 2, 2).

S4 "a strike after r0 lies exactly p columns after a strike of E_r0 of the same row and class, at 90 per cent":
refuted on 5..29 (39 of 59, 0.661); held on 5..23 (10 of 11). The copy at some multiple k p: 59 of 59, 11 of 11.

S5 gate: held (17 tuples, rigid points as in session 66).

Rigid tuples also end their runs well before the class death: c* - e runs from 0 to 16 on 5..29 (0: 5, 2: 3,
3: 4, 5: 11, 6: 4, 7: 6, 8: 16, 11: 4, 12: 2, 13: 3, 16: 2).

### 2.3 Scorecard

| prediction | by | result |
|---|---|---|
| S1 holds, 0 exceptions | mine | held (91 tuples) |
| S1: largest e - r0 at most q/2 | mine | held (2, 5, 7) |
| S2: share 0.01 to 5 per cent | mine | refuted (1.9e-6, 7.5e-7, 5.6e-8) |
| S3: mode at most 3 | mine | held (1, 2, 2) |
| S4: copy at exactly p, 90 per cent | mine | refuted on 5..29 (0.661) |
| S5: the 17 tuples of session 66 reproduced | mine | held |
| the rigid tuples end their runs within q of rigidity | owner (session 66 next test) | held on the three machines |
| q^2 + q + 1 has a prime factor above q | mine (session 67) | FALSE AS STATED (owner: q = 67, 4557 = 3 * 7^2 * 31; 494 primes q < 20,000) |

## 3. Part 2, the kernel: `LineSK29Move`

`C:/dev/primes/proofs/LineSK29Move.lean`, imports `LineSK28Rigid`, 9 theorems, compiled alone with one thread
in 24 s, 0 errors, 0 warnings; olean written.

- `one_class_move`: if every pin of the row i lies in the `-` class of f, the move to u' = f - h (mod p) keeps E
  struck; if every pin lies in the `+` class, the move to u' = f + h does (h with p | 3h - 1). PROVED.
  `twin_hit_minus_move`, `twin_hit_plus_move`: 6(u' + x) + 1 = (6(f + x) - 1) + 6(u' - f + h) - 2(3h - 1), and
  the mirror identity.
- `one_class_neighbour`: such a row has a phase u' in [0, p), u' != f, whose move keeps E struck: the tuple has an
  alive one-row neighbour. PROVED. This is the rule that carries the 254 non-rigid tuples of 5..19 (each has a
  row pinned in one class, session 66).
- `placement_pin_step`: the placed rows strike every column of E before g and miss g; if g is a pin of the row rho,
  then the unplaced row with the least first pin is rho, its first pin is g, and it strikes g. PROVED (the
  written proof of session 66, section 2.3).
- `pins_card`: a rigid tuple of m twin rows has 2m distinct pins in E, so 2m <= |E|. PROVED (pins of two rows
  differ by `opnOff_other`; the two pins of one row differ since p does not divide 2).
- `dies_ends`: if every valid tuple alive on E leaves c open, no valid tuple strikes all of E and c: every run
  ends at c or before. PROVED.
- `opnOff_other`, `not_dvd_h`: helpers.

MirrorLegs (side line, by the owner's direction): `LegsLand` (every q >= 5 has a prime 6n + e in (q, (q + 1)^2)
on both legs; prior art Breusch 1932) and `leg_walk_lands` (under `LegsLand`, the first stop of each leg lies in
the window at a column at most P and is a prime above q). 27 theorems; rebuilt in 16 s.

Audit (`work/S/session68_axioms.txt`, LineSAxioms regenerated with MirrorLegs in it): 446 theorems in 32 files,
446 printed, 0 errors, 0 sorryAx; 420 on propext, Classical.choice, Quot.sound; 17 on propext, Quot.sound; 9 on
propext. The 9 of K29 are on the three axioms.

## 4. Part 3, the written argument: a tuple rigid at r ends its run by r + X

1. PROVED (`rigid_phase_unique`, `rigid_run`). At a rigid r the phase of every row is the only phase on its two
   pins, and the run end e is the first fixed column after r congruent to no pin modulo its row.
2. PROVED (`dies_ends`). e <= c*(a): every run ends at the class death or before.
3. PROVED (`pins_card`). Rigid at r gives 2m distinct pins in E_r, so |E_r| >= 2m and r >= f_2m(a), the 2m-th
   fixed column of the class.
4. PROVED, from 2 and 3. e - r <= c*(a) - f_2m(a), with X = c*(a) - f_2m(a).
5. MEASURED. c* - f_2m = 5 to 8, 13 to 14, 18 to 20 on 5..19, 5..23, 5..29, every one below q; with step 4 this
   gives S1 on the three machines independently of the enumeration.
6. OPEN, the first step that does not go through: "c*(q) - f_2m(q) < q for every q". The ratio of the largest
   value to q rises (0.42, 0.61, 0.69), and c* is bounded only through FW (ROOT). The bound through the class
   death is loose: the measured e - r0 is 2, 5, 7, against 8, 14, 20. The run after rigidity is fixed by the
   tuple's own pins (the copies of a near partition), not by the class death.

The exact statement left: "a tuple rigid at a fixed column r strikes at most three fixed columns after r" (MEASURED:
0, 2, 3 on 5..19, 5..23, 5..29; 0 exceptions in 91 tuples); its form for every q, "e - r < q", is OPEN.

## 5. The ledger of line S, sessions 50 to 68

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

FALSE AS STATED this session: "q^2 + q + 1 has a prime factor above q for every prime q" (owner's check: q = 67,
4557 = 3 * 7^2 * 31); S2 "0.01 to 5 per cent of the tuples have a rigid point" (1.9e-6, 7.5e-7, 5.6e-8); S4 "a
strike after r0 lies exactly p columns after a strike of E_r0 of the same row and class, at 90 per cent" (5..29:
39 of 59).

Written only after this session: as after session 66, the placement law at the pin steps now in the kernel
(`placement_pin_step`); added: e - r <= c* - f_2m (section 4).

## 6. Where line S stands

PROVED in the kernel, added this session: the one-class move and the alive one-row neighbour it gives; the
placement law at the pin steps; 2m distinct pins of a rigid tuple; every run ends by the class death; (e) of the
mirror walk under `LegsLand`. 446 theorems in 32 files, axioms propext, Classical.choice, Quot.sound or fewer.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN.

The rigid tuples: MEASURED on 5..19, 5..23, 5..29, every tuple: a tuple rigid at r ends its run before r + q (e - r
at most 2, 5, 7; at most three struck fixed columns after r). PROVED: e - r <= c* - f_2m. OPEN: e - r < q for
every q; the route through c* stops at c*(q) - f_2m(q) < q (ratios 0.42, 0.61, 0.69). Every tuple that is not rigid
has an alive one-row neighbour (PROVED).

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked).

## 7. Next test

The run after rigidity, in the pins' own terms. Pre-register on 5..19, 5..23, 5..29, every tuple with a rigid point:
for each fixed column x with r0 < x <= e, the rows whose pins (or strikes of E_r0) have copies at x, and the
statement "the fixed columns after r0 that the copies of E_r0 reach number at most the count of the rows whose
two classes both have a strike of E_r0 within p columns of r0", with its exception count; the prediction and the
refutation written first. Alongside, the next machine 5..31 by a search over pin covers (a rigid tuple at r is a
cover of E_r by the rows with 2m pins; build the covers from the pins, not from the 3.3e10 tuples), with the
statement "at most three struck fixed columns after r" pre-registered.
