# Session 65, line S: how a class of the row 5 dies at the real length

Date: 2026-11-30. Script `work/S/session65.py` (parts SIEVE, DEATH); results `s65_sieve.json`,
`s65_death_<q>_01234.json`; kernel `C:/dev/primes/proofs/LineSK27Death.lean`; audit `work/S/session65_axioms.txt`.

## 0. The owner's check of session 64 and the direction

Owner's check: 0 differences. LineSK26Real rebuilt alone in 28 s, 0 errors; LineSAxioms 369 `#print` lines
against 369 theorem declarations in 28 files, 0 sorryAx, 354 on the three axioms. Recomputed: the rows 5, 7
exact table; H_1 and H_rest on every L <= 60, 827 cells, 0 exceptions; class 0 at L = q, D = -1.697, -2.349,
-3.282, death at 25, 33, 43, from the owner's script of session 59 (the same chain method). Step 4 instance
confirmed (row 13 at s = 2 mod 13 in the owner's convention, strikes 9, 13, 22). Correction made in
`session64.md` section 1: the factor of the row p in R_j is p (p - 4 + u_p(j)) / (p - 2)^2.

Direction. Step 7 of session 64 is D_f <= 0 written along the chain, the content of session 61. The new fact is
the death: every class dies at L = 1.3 to 1.5 q, below the factor-2 L, carried by the link term (mu_k = 1 at the
last column). This session works the death. C1 is parked at H_1 <= 0 and H_rest <= 0 (owner's check: the
single-row groups g_B = {p} go positive, largest 0.00024 at L = 35, q = 53, p = 53; H_rest needs the primes of
(L, 3L + 1] modulo the rows <= L).

A note on the convention before the pre-registration. mu_k is the share of the alive tuples that leave c_k
open, and the class dies at the column c* where mu = 1: there every alive tuple leaves c* open, so no alive
tuple has a free row striking c*. The question "which rows strike c*" is therefore asked of the moves: for
each alive tuple and each free row, the two phases of that row on c*, and what moving the row onto one of them
costs on E.

## 1. Pre-registration (written before any run)

Part 0, the gate. The longest run of struck columns of the machine 5..29 over its whole period
(P = 5 * 7 * ... * 29 = 1,078,282,205; corrected after the run from 6,469,693,230, the primorial with 2 and
3, which is not the period of the rows 5..29), by a method other than the chain: the open columns of the period built residue by residue
(the open classes modulo 5, then modulo 5 * 7, and so on, by the Chinese remainder theorem), sorted, and the
largest gap between consecutive open columns, cyclically. Gates: 24 on 5..19 and 33 on 5..23 (session 64, by
the direct sieve). Prediction: 42 on 5..29. Refuted by any other value (then the chain of 5..29 is wrong at its
death columns, and the session 64 table for 5..29 is withdrawn).

Part 1, the death column. On 5..19, 5..23, 5..29, for each class a, c* = the first fixed column with mu = 1,
E = the fixed columns before it, t an alive tuple at c* (every column of E struck), p a free row. A pin of p in
t: a column of E that p strikes in t and no other free row of t strikes. The distance of a column x of E from
c* for the row p: d = (c* - x) mod p; the link distances are 0, h_p, p - h_p.

- D1 (forced by mu = 1; to be proved). For every t, every p, and each of the two phases u' of p on c*: the
  tuple t with p moved to u' leaves a column of E open, and that column is a pin of p in t that u' misses.
  Prediction: 0 exceptions over all (t, p, u'): 2,550 triples on 5..19 (255 tuples, 5 rows), 132 on 5..23 (11
  tuples, 6 rows), 70 on 5..29 (5 tuples, 7 rows), the tuple counts from session 64. Refuted by a move that
  keeps E struck (a code error, since mu = 1 forbids it).
- D2 (from D1). Every free row of every alive tuple at c* has at least one pin. Prediction: 0 exceptions.
- D3. Every free row of every alive tuple at c* strikes at least two columns of E. Prediction: 0 exceptions.
  Refuted by a row with one strike on E.
- D4, the distances. A row is pinned away from c* through a pin at a distance that is not a link distance, or
  through pins at both h_p and p - h_p (D1 needs one of the two). Prediction: the first way at 90 per cent or
  more of the (t, p) pairs on each machine. Refuted by a machine below 90 per cent.
- D5, the last strike. For each (t, p), the last column of E that p strikes, and the number of fixed columns of
  E after it. Prediction: the last strike of p on E lies within the last p window columns before c* at 95 per
  cent or more of the pairs. Refuted by a machine below 95 per cent.
Child: if D4 holds, the law of the death in the parts' terms is "the class dies at the first fixed column c
where every free row of every alive tuple has a pin at a non-link distance from c, or pins at both link
distances h_p and p - h_p"; Part 3 works the step from it.

Part 2, the loss at a linked column. U1: 1 - mu_k <= (1 - mu^U_k) + beta_k, beta_k = the share of the alive
tuples with some free row on a linking phase (a phase of p on c_k and on a column of E). Written proof in
section 4 before the run. Prediction: 0 exceptions at every column of every class of the three machines, up to
the death column. Refuted by one column above the bound (then the written proof has an error).

Written proof of U1 (before the run; section 4 carries the kernel form). Fix c = c_k and E. For a free row p:
T_p = its phases on a column of E, H_p = its two phases on c, J_p = T_p ∩ H_p (the linking phases), m_p = |T_p|.
The chain level of p: on T_p the value t_p (1 if the class of c is new, 1 - 2/p if old), off T_p the value b_p
(max(0, 1 - 2/(p - m_p)) if new, 1 - 2/p if old); "old" means the class of c is among the classes of E, so then
H_p is inside T_p. All levels lie in [0, 1]. The miss of p is 1 if its phase is off H_p, else 0. Claim:
E[(prod lev - prod miss - 1_B) 1_alive] <= 0, B = some row on its J_p. Induction on the rows, the first row p at
the phase u, the rest written with a prime:
(a) u in J_p: prod lev - prod miss - 1_B <= lev(u) prod' lev - 0 - 1 <= 0 pointwise (all levels at most 1).
(b) u in T_p, off J_p: the miss of p is 1 and lev(u) <= 1, so the bracket is at most prod' lev - prod' miss - 1_B'
    and the induction applies to the rest, with alive restricted to the columns p leaves open.
(c) u off T_p: such a phase strikes no column of E, so alive does not depend on which off-T_p phase it is. The
    mean of the miss of p over the off-T_p phases is 1 - |H_p \ T_p| / (p - m_p), which is at least b_p (new:
    |H_p| = 2; old: H_p inside T_p, the mean is 1). So the sum over these phases of the bracket is at most
    (p - m_p) b_p (prod' lev - prod' miss - 1_B') (using prod' miss >= 0, 1_B' >= 0 and b_p <= 1), and the
    induction applies with the same alive function for all of them.
Sum over the phases of p: <= 0. Divide by the share of the alive tuples: mu^U_k - mu_k - beta_k <= 0, which is
U1. QED. The hypotheses used: levels in [0, 1]; a phase in T_p off J_p misses c; a phase off T_p strikes no
column of E; the mean miss off T_p at least b_p.

## 2. Part 0: the gate

The open columns of the period built residue by residue (the classes n mod p with p not dividing
(6n - 1)(6n + 1), combined row by row), sorted, the largest cyclic gap between consecutive open columns, minus 1:

| machine | period | open columns (= prod (p - 2)) | longest struck run | chain (session 64) |
|---|---|---|---|---|
| 5..19 | 1,616,615 | 378,675 | 24 | 24 |
| 5..23 | 37,182,145 | 7,952,175 | 33 | 33 |
| 5..29 | 1,078,282,205 | 214,708,725 | 42 | 42 |

0 differences; the prediction 42 held. The session 64 table for 5..29 stands.

## 3. Part 1: the death column

Results on the 15 classes (`s65_death_19_01234.json`, `_23_`, `_29_`). Alive tuples at the death column: 20, 20,
63, 76, 76 (5..19); 1, 1, 1, 4, 4 (5..23); 1, 1, 1, 1, 1 (5..29). No alive tuple strikes c* (mu = 1).

| statement | 5..19 | 5..23 | 5..29 | result |
|---|---|---|---|---|
| D1: every move of a row onto a phase on c* opens a pin of that row, missed by the new phase | 2,550 triples, 0 exceptions | 132, 0 | 70, 0 | held |
| D2: every row of every alive tuple has a pin | 1,275 pairs, 0 exceptions | 66, 0 | 35, 0 | held |
| D3: every row strikes at least two columns of E | 84 exceptions | 0 | 0 | refuted on 5..19 |
| D4: a pin at a distance from c* that is no link distance | 1,275 of 1,275 | 66 of 66 | 35 of 35 | held (100 per cent) |
| D5: the last strike on E within the last p window columns | 1,275 of 1,275 | 60 of 66 (0.909) | 35 of 35 | refuted on 5..23 |

FALSE AS STATED:
- D3, "every free row of every alive tuple at c* strikes at least two columns of E". Instance: 5..19, class 2,
  c* = 23, the tuple (1, 6, 3, 5, 18) of the rows 7, 11, 13, 17, 19 (phase u strikes n = u, u + h_p mod p, the
  convention of `session64.py`). The row 19 at the phase 18 strikes the window at 12 and 18; 12 is struck by the
  row 5, so 18 is its only column of E, and it is a pin.
- D5, "the last strike of p on E lies within the last p window columns before c*, at 95 per cent of the pairs".
  Instance: 5..23, class 0, c* = 33, the tuple (3, 8, 5, 2, 13, 20) of the rows 7..23: the row 7 at the phase 3
  last strikes E at 22 (11 columns before c*); its later window strikes 24, 29, 31 fall on columns of the row 5.

The mechanism. A free row p at the phase u strikes two classes modulo p, u and u + h_p. A one-row move to a
phase u' keeps the tuple alive exactly when u' strikes every pin of p (the columns of E that p alone strikes;
the other columns stay struck by the other rows). The two phases on c* strike the columns at the distances 0 and
p - h_p from c* (the phase c*) and 0 and h_p (the phase c* - h_p). So the move is blocked by any pin at a
distance from c* that is not a link distance, and by pins at both h_p and p - h_p. At every death column of the
three machines every row of every alive tuple is blocked the first way. Which rows: all of them, every free row
of every alive tuple carries such a pin (pins per row 1 to 6 on 5..19, 2 to 5 on 5..23, 2 to 4 on 5..29).

Rigidity (read after the run, a second reading of the same data). The phases of p sharing a class with u are u
itself and its two neighbours on the cycle u -> u + h_p: the neighbour u - h_p keeps the class u, the neighbour
u + h_p keeps the class u + h_p. So a row whose pins meet both of its classes has no move at all, and a row whose
pins lie in one class has one move, to the neighbour keeping that class, which strikes c only if c lies in the
neighbour's other class.

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| rows with pins in both classes (no move) | 613 of 1,275 | 66 of 66 | 35 of 35 |
| rows with pins in one class, c* off the neighbour's other class | 662 | 0 | 0 |
| alive tuples with every row pinned in both classes | 1 of 255 | 11 of 11 | 5 of 5 |

On 5..23 and 5..29 every alive tuple at the death column is rigid: no row of it can move to any other phase and
keep the tuple alive. Each such tuple is the only alive tuple among its one-row neighbours, and it dies at its
own first open fixed column.

The law of the death, in the parts' terms (PROVED, section 4: `death_move`, `strike_has_row`, `twin_rigid`,
`twin_neighbour_minus`, `twin_neighbour_plus`). A class with alive tuples at the fixed column c survives c
exactly when some alive tuple has a free row that strikes c, or a free row with no pin, or a free row whose
pins all lie in one of its classes with c in the other class of the neighbour phase keeping it. The class dies
at the first fixed column c where every free row of every alive tuple has a pin and either has pins in both of
its classes or has its pins in one class with c off the neighbour's other class. Exception count: 0 on the three machines (it is a theorem); the first way
carries every row on 5..23 and 5..29, and 613 of 1,275 rows on 5..19.

## 4. Part 2: the loss at a linked column, and the kernel

U1 checked at every column of every class up to the death column: 70 columns (5..19), 100 (5..23), 128
(5..29), 0 exceptions (least slack -1.1e-16, rounding). The share of the bound used, (mu^U_k - mu_k) / beta_k
at the linked columns with beta_k > 0: largest 0.674, 0.598, 0.535; median 0.348, 0.189, 0.068.

New file `LineSK27Death.lean` (imports K26, K20): 589 lines, 20 theorems, 31 s alone with the olean written.

- U1, PROVED (kernel). `union_core`, `union_bound` for any rows with the row hypotheses `RowOK` (levels in
  [0, 1], J inside T, a phase in T off J misses c, the mean miss off T at least the level b) and an alive
  function `G >= 0` that does not see which phase off T a row takes (`FreshInv`); `freshInv_cover` (the alive
  indicator of K20 has it); `rowOK_chain` (the chain levels of K20 satisfy `RowOK` when a row has at most two
  phases on c and an old row has its phases on c striking E); `allOK_twin`, `union_twin`: two teeth, rows
  prime >= 5, `E[prod lev * 1_alive] <= E[1_open(c) * 1_alive] + E[1_B * 1_alive]`.
- The death law, PROVED (kernel). `death_move`: if every valid alive tuple leaves c open, then moving the row i
  of a valid alive tuple onto a phase u' on c opens a column x of E with the row i striking x at its old phase,
  u' missing x, and x open in the moved tuple (so no other row strikes x: a pin). `strike_has_row`: an alive
  tuple that strikes c has a row on c (its own move). With `valid_set`, `opn_set_hit`, `opn_set_pin`.
- Rigidity, PROVED (kernel), two teeth, p prime >= 5: `twin_rigid`: a phase f' that strikes one column of each
  class of f (p | 6(f + x) - 1, p | 6(f + y) + 1) is f modulo p. `twin_neighbour_minus`, `twin_neighbour_plus`:
  a phase f' other than f on the class of x has 6(f' - f) = -2 mod p; on the class of y, 6(f' - f) = 2 (the two
  neighbours, f' = f -+ 3^-1).
- With `indB_cons`, `indO_cons`, `indB_bounds`, `indO_bounds`, `prodLev_bounds`, `Ex_nonpos`.

Audit over 29 files: 389 `#print axioms` lines against 389 theorem declarations, 0 errors, 0 sorryAx; 373 on
propext, Classical.choice, Quot.sound; 8 on propext and Quot.sound; 8 on propext. Of the 20 new: 19 on the
three, `opn_set_pin` on propext and Quot.sound (`work/S/session65_axioms.txt`).

## 5. Part 3: the written argument from the death law

Statement attempted: a class with a start alive at the fixed column c has property X(c): some alive tuple has a
free row that strikes c, or a free row with no pin, or a free row with its pins in one class and c in the other
class of the neighbour phase keeping it. X fails at the first column where Y(c): every free row of every alive
tuple has a pin and is rigid (pins in both classes) or one-class with c off the neighbour's other class.

Step 1. The class survives c iff some alive tuple has a one-row move onto a phase on c that keeps it alive.
PROVED (kernel): `strike_has_row` (an alive tuple striking c is its own move), `death_move` (a move that keeps
the tuple alive gives an alive tuple striking c, so death forbids it; each blocked move opens a pin).

Step 2. A move of the row p keeps the tuple alive iff the new phase strikes every pin of p; the phases sharing a
class with the phase f are f and its two neighbours f -+ 3^-1, each keeping one class. PROVED (kernel):
`twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus`. So X(c) fails exactly when Y(c) holds: PROVED (Steps
1 and 2 together; the assembly of the two into one kernel statement over tuples is written, the parts are
kernel theorems).

Step 3. Rigidity is kept as the window grows: a pin of p in t stays a pin when E gains columns (the tuple is
fixed; a new column of E is a new column, the old ones keep their strikes). So a rigid alive tuple stays rigid,
has no alive one-row neighbour, and dies at its own first open fixed column. PROVED (written).

Step 4. MEASURED: at the death column Y holds by rigidity alone on 5..23 and 5..29 (11 of 11, 5 of 5 alive
tuples rigid); on 5..19, 1 of 255 tuples is rigid and the other rows are one-class with c* off the shift.

Step 5, the first step that does not go through (OPEN). For FW at the factor-2 length one needs Y at some fixed
column c <= L2 with the alive set then empty after c, for each of the five classes, every q. The exact
inequality left: R(q) <= L2(q) - 1, R(q) the longest run of struck columns of the machine 5..q (Part 0), L2(q)
the least L with P (1 - d)^L < 2. MEASURED: R = 24, 33, 42 against L2 = 51, 70, 91 (R / q = 1.26, 1.43, 1.45).
The death law turns this into a statement on rigid tuples: every tuple alive at a column c0 is rigid from some
column on, and a rigid tuple's run ends at its own first open fixed column; what is missing is a bound on that
column for a rigid tuple, in terms of the rows, from the pins: each row of a rigid tuple holds a pin in each of
its two classes, so the tuple's rows hold at least 2 (number of free rows) columns of E alone.

## 6. Scorecard

| prediction | by | result |
|---|---|---|
| the longest struck run of 5..29 is 42 (gates 24, 33) | mine | held |
| D1, D2: every move onto c* opens a pin; every row has a pin | mine | held (0 exceptions; a theorem) |
| D3: every row strikes two or more columns of E | mine | refuted on 5..19 (84 rows) |
| D4: a non-link pin at 90 per cent or more of the pairs | mine | held (100 per cent on all three) |
| D5: the last strike on E within p columns at 95 per cent | mine | refuted on 5..23 (0.909) |
| U1 at every column | mine | held (0 exceptions); PROVED in the kernel |
| the death is carried by the link term | owner (session 64 reading) | held: the death column is where every one-row move onto c* opens a pin |

## 7. The ledger of line S, sessions 50 to 65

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

FALSE AS STATED this session: D3 (5..19, class 2, c* = 23, row 19 at the phase 18: one column of E); D5 (5..23,
class 0, c* = 33, row 7 at the phase 3: last strike on E at 22).

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57); the assembly of the death law over tuples and the persistence of rigidity (65).

## 8. Where line S stands

PROVED in the kernel, added this session: U1 (`union_twin`); the death move (`death_move`); the rigidity of a
phase in two teeth (`twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus`). 389 theorems in 29 files,
axioms propext, Classical.choice, Quot.sound or fewer.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN. The death of a class is now a
law in the parts' terms: the class survives the fixed column c iff some alive tuple has a free row on c, a free
row with no pin, or a free row with its pins in one class and c in the other class of the neighbour phase; it
dies where every row of every alive tuple is pinned away. The open step: R(q) <= L2(q) - 1, the longest struck
run of 5..q below the factor-2 length, through a bound on the run of a rigid tuple (MEASURED: R = 24, 33, 42
against L2 = 51, 70, 91; every tuple alive at the death rigid on 5..23 and 5..29).

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked; H_rest needs the primes of (L, 3L + 1] modulo the
rows <= L).

## 9. Next test

Pre-register on 5..19, 5..23, 5..29, every class: the rigid point of each tuple alive at the death (the first
fixed column from which every free row of the tuple has pins in both classes), with the statement "every tuple
alive at the death column is rigid from a column at most q on", prediction and refutation written first; and
the run of a rigid tuple against the pins it holds (each row two pins at least, so 2 times the number of free
rows columns of E held alone). Kernel alongside: the assembly of the death law over tuples (`twin_rigid` with
`death_move`: a rigid alive tuple has no alive one-row neighbour) and the persistence of pins as E grows.
