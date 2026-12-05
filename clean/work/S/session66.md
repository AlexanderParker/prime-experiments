# Session 66, line S: the pins of the rigid tuples, and where a run ends

Date: 2026-11-30. Machines 5..19, 5..23, 5..29. Script `work/S/session66.py` (input: the alive tuples at the
death column, `s65_death_{q}_01234.json`); kernel `proofs/LineSK28Rigid.lean`.

## 0. The owner's check of session 65, and the direction

0 differences. LineSK27Death rebuilt alone with one thread in 53 s, 0 errors; LineSAxioms 389 against 389 in 29
files, 0 sorryAx. The gate confirmed by the owner's own sieve of the whole period (24, 33, 42; open columns
378,675, 7,952,175, 214,708,725, each the product of (p - 2)). The D3 and D5 instances confirmed. One gap:
`union_twin` takes `OldOK` as a hypothesis; with "old" as in K20 (the class of c met by a column of E) it holds
by definition, to be derived this session (`oldOK_of_old`).

Direction: the death law is the exact description of a local maximum of the run under one-row moves; step 5
(R(q) <= L2(q) - 1) is FW itself. New is rigidity: on 5..23 and 5..29 every tuple alive at the death is rigid,
and by `twin_rigid` each row's phase is then fixed by two of its pins. This session: what a rigid tuple's pins
look like, and whether the pins fix where its run ends.

Conventions (as `session64.py`, `session65.py`): the free row p at the phase u strikes n iff n = u or
n = u + h_p mod p, h_p = 3^-1 mod p; class A of the row is u mod p, class B is u + h_p mod p. The fixed columns
of the class a of the row 5 are the n >= 1 with (n + a) mod 5 not in {1, 4}. E = the fixed columns before the
death column c*. A pin of the row p in the tuple t over a window W: a column of W struck by p and by no other
free row of t. A row is rigid when it has pins in both classes; a tuple is rigid when every free row is.

## 1. Pre-registration (written before the run)

Inputs: the alive tuples at c* of session 65, 255 on 5..19 (20, 20, 63, 76, 76 by class), 11 on 5..23
(1, 1, 1, 4, 4), 5 on 5..29 (1 each). Gate inside the script: every tuple strikes every column of E and leaves
c* open (an assert); the rigid point is checked on the prefixes directly (rigid at the prefix ending there, not
at the one before).

(R1) Statement: every tuple alive at the death column is rigid from a column at most q on (the rigid point: the
first column of E at which every row has pins in both classes; pins persist as the window grows, so this is the
largest of the rows' own points, the later of a row's two first pins). On 5..19 the statement is refuted by the
session 65 data already (254 of 255 tuples are rigid at no column of E); the test is on 5..23 and 5..29.
Prediction: FALSE AS STATED. The largest rows have one column of each class in 1..p, so a rigid point at most q
needs both of them fixed and pinned; I expect the rigid point above q for at least one tuple on each of 5..23
and 5..29, and the rigid point at 0.8 c* or later for at least half of the 16 tuples. Refutation: all 16 rigid
points at most q. Child if it holds: the kernel statement "rigid by the column q", from the rows' two classes
in 1..q.

(R2) Statement: in a rigid tuple each row p has a pin x_p in one class and y_p in the other with
y_p - x_p = h_p or p - h_p mod p. This holds for any pin in each class (the classes are u and u + h_p): a
consequence of the definition, 0 exceptions expected, PROVED by the definition (the kernel form is
`twin_rigid`'s hypotheses). Recorded: the pair of first pins (one per class, in window order), d = y_p - x_p as
an integer, d mod p (h or p - h), d // p, and the order of the rows by first pin. Predictions: d // p = 0
(the two first pins within one period of the row) for 70 per cent of the rows or more; the order of the first
pins carries no rank relation with p (Spearman between p and the first-pin position in [-0.5, 0.5] for most
tuples). Refutation: d // p = 0 for under 70 per cent; |rho| > 0.5 on most tuples (then the order by p is the
child).

(R3) Statement: in the order of the rows' first pins, the k-th row strikes g_k, the first column of E struck by
none of the rows placed before it. Recorded: at each step, g_k, whether the row strikes it, whether g_k is its
first pin, which class it is struck in, and how many unplaced rows strike g_k. Prediction: FALSE AS STATED, with
an exception on at least one of the machines; the row strikes g_k at 80 per cent of the steps or more.
Refutation: 0 exceptions on all three machines (then the placement law is MEASURED, and its proof from the pins
is the child).

(NR) 5..19, the non-rigid tuples: for every row pinned in one class, the class kept, the class its neighbour
phase adds (u - h_p for a row pinned in A, u + 2 h_p for a row pinned in B), the residue j of c*
(c* = u + j h_p mod p), and the columns of E in its unpinned class with the rows that also strike them.
Prediction: c* lies outside the added class at every such row (0 exceptions; forced by the death law, else the
move gives an alive tuple striking c*); the unpinned class has columns of E, all struck by a second free row,
at 80 per cent of the rows or more (the rest: no column of E in that class). The one-row move components of the
alive set: I expect each component to be a product of independent two-way choices of the one-class rows
(size 2^k). Refutation: a component that is no product.

(RUN) Statement: a rigid tuple with the pin pairs P ends its run at the first fixed column after E congruent to
no x_p and no y_p modulo p. Prediction: equal to c* at 16 of 16 rigid tuples (it follows from R2 and the two
classes; a check of the script).

## 2. Results

Gates passed in the script: every one of the 271 tuples strikes every column of E and leaves c* open; every
rigid point checked on the prefixes (rigid at the prefix ending there, not at the one before). Output
`s66_pins_19.json`, `s66_pins_23.json`, `s66_pins_29.json`.

### 2.1 R1, the rigid point

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| tuples alive at c* | 255 | 11 | 5 |
| rigid at c* | 1 | 11 | 5 |
| rigid points | 21 | 28, 29, 29, 29, 30, 30, 31, 31, 31, 32, 32 | 36, 38, 39, 39, 40 |
| rigid point at most q | 0 of 1 | 0 of 11 | 0 of 5 |
| c* - rigid point | 2 | 2 to 5 | 3, 3, 3, 3, 7 |
| rigid point / c* | 0.91 | 0.85 to 0.94 | 0.84 to 0.93 |

FALSE AS STATED: "every tuple alive at the death column is rigid from a column at most q on". Instance: 5..23,
class 0, c* = 33, the tuple (3, 8, 5, 2, 13, 20) of the rows 7..23 is rigid from the column 30 on (the row 11
gets its second-class pin at 30; the row points are 7: 15, 11: 30, 13: 27, 17: 25, 19: 13, 23: 28). On 5..19
the statement fails already at c* (254 of 255 tuples rigid at no column of E).

The mechanism: a row becomes rigid at the later of its two first pins, and the largest of these comes 2 to 7
columns before c*. Rigidity is a property of the end of the run: the last pin that makes the tuple rigid is
placed within 7 columns of the death on all 17 rigid tuples.

The pins fill the window. Each column of E is struck once (a pin), twice or three times:

| | 5..19 (1 tuple) | 5..23 (11) | 5..29 (5) |
|---|---|---|---|
| \|E\| | 13 | 19 | 24, 25 |
| pins | 12 | 16, 17 | 20, 21 |
| shared columns (struck by 2 or 3 rows) | 1 | 2 or 3 | 4 |
| pins / \|E\| | 0.92 | 0.84 to 0.89 | 0.83, 0.84 |

On 5..29 the shared columns of the class 0 tuple are 2 (three rows), 25, 30, 38; of class 2: 5, 13, 18, 41
(three rows). Shared columns sit at both ends of the window and inside it.

### 2.2 R2, the pin pairs

For every rigid row the first pins in the two classes, x_p < y_p in window order, have y_p - x_p = h_p mod p
when the class A pin comes first and p - h_p when the class B pin comes first: 0 exceptions on 5 + 66 + 35 rows
(PROVED by the definition: the classes are u and u + h_p).

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| rows | 5 | 66 | 35 |
| d mod p = h_p (A first) / p - h_p (B first) | 2 / 3 | 26 / 40 | 26 / 9 |
| d // p = 0, 1, 2 | 5, 0, 0 | 42, 22, 2 | 30, 4, 1 |
| share with d // p = 0 | 1.00 | 0.636 | 0.857 |
| tuples with Spearman(p, first-pin position) in [-0.5, 0.5] | 1 of 1 | 7 of 11 | 4 of 5 |

The prediction "d // p = 0 for 70 per cent of the rows or more" is refuted on 5..23 (0.636). Instance: 5..23,
class 0, the row 7 at the phase 3 has its first pins 3 (class A) and 15 (class B): d = 12 = h_7 + 7, one
period. The order of the first pins carries no rank relation with p on most tuples (|rho| above 0.5 on 4 of 11
tuples of 5..23, all of them the tuples where the row 7 pins last and the row 13 or 17 first, and on 1 of 5 of
5..29).

The full pin pairs of 5..29, class 0 (tuple 4, 2, 3, 16, 8, 7, 10 of the rows 7..29): 7: (18, 23) d = 5;
11: (13, 17) d = 4; 13: (3, 12) d = 9; 17: (5, 33) d = 28 = (p - h) + p; 19: (8, 40) d = 32 = h + p; 23: (7, 15)
d = 8; 29: (10, 20) d = 10. Order by first pin: 13, 17, 23, 19, 29, 11, 7.

### 2.3 R3, the placement

| | 5..19 | 5..23 | 5..29 |
|---|---|---|---|
| steps (rows x tuples) | 1,275 | 66 | 35 |
| the k-th row misses g_k | 164 | 6 | 14 |
| share of steps where the row strikes g_k | 0.871 | 0.909 | 0.600 |
| tuples with an exception | 112 of 255 | 4 of 11 | 4 of 5 |
| steps with g_k struck by 2 or more unplaced rows | 331 | 12 | 18 |
| steps with g_k the row's first pin | 944 | 54 | 17 |

FALSE AS STATED: "in the order of the rows' first pins, the k-th row strikes g_k". Instance: 5..29, class 0,
the tuple (4, 2, 3, 16, 8, 7, 10): the first fixed column 2 is struck by the rows 7, 11 and 19 (no pin); the row
with the earliest pin is 13 (pin 3), and it misses 2; so do 17 and 23, the next two in pin order; the row 19
placed fourth strikes 2. The prediction "the row strikes g_k at 80 per cent of the steps" is refuted on 5..29
(0.600).

What holds (PROVED, written): at every step where g_k is a pin, the k-th row strikes it. Every column before g_k
is struck by a placed row, so it is no pin of an unplaced row; the pins of the unplaced rows all lie at g_k or
after; if g_k is a pin, of the row rho say, then rho's first pin is g_k, the least first pin among the unplaced
rows, so rho is the k-th row. So every exception sits at a shared column: g_k struck by two or more unplaced
rows (164 of 331, 6 of 12, 14 of 18 such steps are exceptions; 0 exceptions at the other steps).

### 2.4 NR, the non-rigid tuples of 5..19

662 rows of the 254 non-rigid tuples are pinned in one class (every other row of them is rigid); the row 7 is
rigid in every one of the 255 tuples. By row: 11: 152, 13: 254, 17: 120, 19: 136. Kept class: A at 331, B at 331.

- c* off the class the neighbour phase adds (u - h_p for a row pinned in A, u + 2 h_p for a row pinned in B):
  662 of 662, 0 exceptions. Forced by the death law: if c* were in that class, the move to the neighbour would
  keep every pin and strike c*, an alive tuple striking c* (`death_iff_pins`). The residue j of c*
  (c* = u + j h_p mod p) takes the values 2 to 8, 10, 11, 15 to 17 for the rows pinned in A, and 3 to 9, 11, 12, 16 to 18 in B (the same list shifted by one).
- Why one class: the unpinned class has columns of E, each struck also by a second free row (404 columns) or by
  two more (16), at 420 of the 662 rows; at the other 242 the unpinned class has no column of E (each of its
  columns before c* is a column of the row 5). 561 of the 662 rows have an unpinned-class window column on a
  column of the row 5. The prediction "80 per cent with shared columns" is refuted (0.634).
- The one-row move components of the alive set: 4, 4, 10, 13, 13 components in the five classes, sizes 1 to 12.
  FALSE AS STATED: "every component is a product of independent choices of the rows". Instance: class 0,
  c* = 25, a component of 6 tuples whose rows 11, 13, 19 take 2 phases each (a product would have 8). The one
  isolated tuple (component of size 1) is the one rigid tuple (class 2).

### 2.5 RUN

A rigid tuple with the pin pairs P ends its run at the first fixed column after E congruent to no x_p and no
y_p modulo p: equal to c* at 1 + 11 + 5 = 17 of 17 rigid tuples (the check of `rigid_run`, section 3).

## 3. Part 2: the kernel

New file `LineSK28Rigid.lean` (imports K27): 339 lines, 21 theorems; compiled alone with one thread in 25 s,
0 errors, 0 warnings; olean written.

- `oldOK_of_old`, `union_twin_old`. With K20's old marking `oldMark E c p` (the class of c modulo p met by a
  column of E), `OldOK` holds by definition (`twin_hit_shift`: a column x = c mod p is struck by the same phases
  as c). So U1 in two teeth holds for every list of rows prime >= 5, with no other hypothesis:
  `E[prod lev * 1_alive] <= E[1_open(c) * 1_alive] + E[1_B * 1_alive]`.
- `opnOff`, `opn_set_eq`, `move_keeps_iff`. `opnOff rs l i x`: x is open to every row of l except the row i.
  A one-row move of the row i to u' keeps E struck iff u' strikes every pin of the row (every x in E with
  `opnOff = true`).
- `death_iff`. For any rows: every valid alive tuple leaves c open iff no valid alive tuple has a one-row move
  onto c (to a phase striking c) that keeps E struck. `death_iff_pins`: iff every such move misses a pin of the
  moved row. This is the death law assembled over tuples.
- `alive_mono`, `pin_persist`, `rigid_persist`. Alive over E' gives alive over every E within E'; a pin over E
  is a pin over every E' containing E; a rigid row's pins in E forbid every move keeping E' struck.
- `twin_hit_pins`. Two teeth, p prime >= 5: with a pin x in one class of the phase f (p | 6(f + x) - 1) and y in
  the other (p | 6(f + y) + 1), the row strikes c iff c = x or c = y mod p.
- `rigid_phase_unique`: the phase of a rigid row is the only phase in [0, p) striking both its pins.
  `rigid_no_move`: a rigid row has no move keeping E struck. `rigid_isolated`: a valid tuple whose every row is
  rigid has no alive one-row neighbour (every move keeping E struck is the identity).
- `opn_iff_rows`, `rigid_run`. A tuple with pin pairs (x_i, y_i) leaves c open iff c is congruent to no pin
  modulo its row.
- Helpers `set_self_of_get`, `valid_mem`, `valid_length`, `lt_of_get`, `get_some_of_len`.

Audit over 30 files: 410 `#print axioms` lines against 410 theorem declarations, 0 errors, 0 sorryAx; 391 on
propext, Classical.choice, Quot.sound; 10 on propext and Quot.sound; 9 on propext. Of the 21 new: 18 on the three;
`set_self_of_get` on propext; `lt_of_get`, `get_some_of_len` on propext and Quot.sound
(`work/S/session66_axioms.txt`).

## 4. Part 3: where a rigid run ends

The statement, from R2 and RUN: a rigid tuple whose pins are P = {(x_p, y_p)} (for each free row p a pin in each
class of its phase) ends its run at the first fixed column after E that is congruent to no pin of P modulo the
pin's row: c != x_p and c != y_p mod p for every free row p.

Step 1. The phase of a rigid row is fixed by its two pins: the only phase in [0, p) striking both. PROVED
(kernel): `rigid_phase_unique` (from `twin_rigid`).

Step 2. The row at that phase strikes the column c iff c = x_p or c = y_p mod p: its two classes are the classes
of its two pins. PROVED (kernel): `twin_hit_pins`.

Step 3. The tuple leaves c open iff c is congruent to no pin modulo its row; so its run ends at the first fixed
column after E with that property. PROVED (kernel): `rigid_run`. Check: 17 of 17 rigid tuples (2.5).

Step 4. A rigid alive tuple is isolated: no one-row move keeps E struck, at E and at every larger window, so it
dies at its own run end, and the class dies at c exactly when every alive tuple's pins miss c. PROVED (kernel):
`rigid_isolated`, `rigid_persist`, `death_iff_pins`. MEASURED: every tuple alive at the death rigid on 5..23
and 5..29 (11 of 11, 5 of 5); on 5..19, 1 of 255.

Step 5. Where P sits. MEASURED (17 rigid tuples): the tuple becomes rigid 2 to 7 columns before c*; the pins
are 83 to 92 per cent of E, the rest 1 to 4 columns struck two or three times; pin pairs within one period of
the row at 0.64 to 1.00 of the rows.

Step 6, the first step that does not go through (OPEN). For FW at the factor-2 length one needs, for every q and
every class of the row 5, that no tuple strikes every fixed column of [1, L2(q)]. In the parts' terms: every
tuple alive at its rigid point, with pin pairs P, has its first fixed column congruent to no pin at most
L2(q); and every tuple alive at a death column is rigid there. The second half is FALSE AS STATED on 5..19
(254 of 255 tuples at the death are not rigid; those die by the one-class rule of 2.4). The exact statement
left is R(q) <= L2(q) - 1 (24, 33, 42 against 51, 70, 91): for every q, every set of 2 classes per free row p
in two teeth (x_p, x_p + h_p mod p) and the two classes of the row 5 leave a column of [1, L2(q)] open. Step 3
turns the bound into one on the first column congruent to no pin; the pins are representatives of the classes,
so this is FW itself in the pins' coordinates (ROOT).

## 5. Scorecard

| prediction | by | result |
|---|---|---|
| R1 FALSE AS STATED: a rigid point above q on 5..23 and on 5..29 | mine | held (0 of 11, 0 of 5 at most q) |
| R1: rigid point at 0.8 c* or later for half the tuples | mine | held (all 17 at 0.84 c* or later) |
| R2: y_p - x_p = h_p or p - h_p mod p | mine | held (0 exceptions; by the definition) |
| R2: first pins within one period at 70 per cent of the rows | mine | refuted on 5..23 (0.636) |
| R2: no rank relation of the first-pin order with p on most tuples | mine | held (12 of 17 within [-0.5, 0.5]) |
| R3 FALSE AS STATED | mine | held (164, 6, 14 exceptions) |
| R3: the row strikes g_k at 80 per cent of the steps | mine | refuted on 5..29 (0.600) |
| NR: c* off the added class at every one-class row | mine | held (662 of 662; forced by `death_iff_pins`) |
| NR: the unpinned class has shared columns of E at 80 per cent | mine | refuted (0.634) |
| NR: every move component a product | mine | refuted (class 0, a component of 6 on three two-phase rows) |
| RUN: the run end from the pins equals c* | mine | held (17 of 17); PROVED (`rigid_run`) |
| on 5..23 and 5..29 each row's phase is fixed by two of its pins | owner | held: `rigid_phase_unique`, `rigid_isolated` |

## 6. The ledger of line S, sessions 50 to 66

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

FALSE AS STATED this session: R1 (5..23, class 0, the tuple (3, 8, 5, 2, 13, 20), rigid from 30 > 23); R3
(5..29, class 0, the tuple (4, 2, 3, 16, 8, 7, 10): the first column 2 is struck by the rows 7, 11, 19 and the
row 13, first in pin order, misses it); "every move component on 5..19 is a product" (class 0, c* = 25, a
component of 6 tuples on three two-phase rows).

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57); the placement law at the pin steps (66).

## 7. Where line S stands

PROVED in the kernel, added this session: the death law over tuples (`death_iff`, `death_iff_pins`); the
persistence of alive and of pins (`alive_mono`, `pin_persist`, `rigid_persist`); in two teeth, the pins fix the
phase and the run (`twin_hit_pins`, `rigid_phase_unique`, `rigid_isolated`, `rigid_run`); U1 with no hypothesis
beyond the rows (`union_twin_old`). 410 theorems in 30 files, axioms propext, Classical.choice, Quot.sound or
fewer.

The twin line stands at FW(q), needed at one L <= W with P (1 - d)^L < 2. OPEN. A rigid tuple whose pins are P
ends its run at the first fixed column congruent to no pin of P modulo the pin's row (PROVED). The open step:
R(q) <= L2(q) - 1 (24, 33, 42 against 51, 70, 91), in the pins' coordinates the first column congruent to no
pin at most L2(q), for every tuple; at the death the tuples are rigid on 5..23 and 5..29, rigid only 2 to 7
columns before c*, with the pins 83 to 92 per cent of the window.

C1 in two teeth stands at H_1 <= 0 and H_rest <= 0 (parked).

## 8. Next test

Pre-register on 5..19, 5..23, 5..29, every class: every tuple that is alive at some fixed column r and rigid
there (not only those alive at c*), with its run end e from `rigid_run`; the statement "a tuple rigid at the
column r ends its run before r + q" (the clue: at the death, rigidity comes 2 to 7 columns before c*), the
distribution of e - r, prediction and refutation written first. Kernel alongside: the one-class move (a row
pinned in one class only keeps every pin at the neighbour phase f -+ 3^-1, so the tuple has an alive one-row
neighbour; the rule that carries the 254 non-rigid tuples of 5..19), and the placement law at the pin steps.
