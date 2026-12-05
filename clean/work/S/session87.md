# Session 87, line S: the moving mirror on one leg, one row first

PRE-REGISTRATION (written before the check script ran)

Part 1. Prediction: under M_s row r has its own tooth at the class a_r = 6^-1 mod r and its mirror tooth at
a_r - (s + h_r) mod r, so one tooth iff r | 3s + 1 (C1: rows 5..43, s = -80..80, 0 exceptions). M_s keeps the leg's
open set of the machine 5..q iff P | 3s + 1 (C2: machines 5..7, 5..11, 5..13, s in -3P..3P). The centre of M_s is an
alignment at every cut only at s = 0 (C3: s in -300..300). Refuted by any exception. Kernel laws: `twin_cell_iff`
decides the case s = 0, `two_teeth` (K47) the case t = p; the general s is not decided by them.
Part 2. Prediction: the carry by p conjugates M_s to M_s' with t' = p* t for every s (C4, 0 exceptions); at a cut below
p it maps the alignments about M_s one to one onto those about M_s' on p's comb (C5, eight cases, the two sets equal);
row p's tooth k_p + p* m holds p* x(m) and M_(s_p) pairs tooth m with tooth -m (C6). `openc_carry` (K47) decides the
open part; the conjugation is new algebra.
Part 3. Prediction: about M_(s_p) the numbers of a pair have the same sign and add to 2p in absolute value between home
and its image, opposite signs and 2p apart outside (C7); off the comb no row divides both numbers. The leg's own
symmetries take the alignments about M_0 onto those about M_t iff t = +1 or -1 mod P (C10). Refuted by any exception;
if C10 fails, the child is the exact orbit of A_1.
Part 4. Prediction: at t = p* p'* the alignments split into four disjoint parts, three of them carries (C8); at the top
of the ladder, taking row p out loses exactly one class mod p (C9); every column other than home is the carry by its
least row of a column with no smaller row (C11). `struck_eventually` (K36, B6) decides that home is the only alignment
no machine blocks; `root_iff_twin` (K36) decides the window form.
Added after C1..C11 had run and before C12 ran: (a) of Part 3.3, "the translation by k_p (home to row p's own column)
carries the alignments about M_0 onto those about M_(s_p) iff every row up to the cut divides k_p". Refuted by any
exception (C12).

STATUS. Every pre-registered statement was decided. Two of my own pre-registered wordings are FALSE AS STATED and are
corrected (3.2 ends of the stretch; 3.3(a) the condition on k_p). The six facts of the manager's pre-check (M1..M6) are
confirmed, M4 with the exact placement of its ends. The statement left (Part 4.4) is equal to the twin statement and
names one object: the turn-conjugate of a single-row mirror. Kernel: `LineSK48Mirror`, 14 theorems.

Frame. The leg line: column j holds x(j) = 6j - 1 (j <= 0: minus the right member of column |j|; home x(0) = -1).
Open at cut c: no row 5..c divides x(j). The mirror M_s: j -> -j - s; on numbers x -> -x - 2t, t = 3s + 1. An
alignment about M_s at cut c: x(j) and x(-j - s) both open. A_t (or A_s) is the set of alignments about that mirror.
The signed row p* (p* = 1 mod 6), row p's own column k_p = -(p* - 1)/6 with x(k_p) = -p*. The carry by a multiplier
u = 1 - 6k: column j -> k + u j, number x -> u x. h_r = 3^-1 mod r, a_r = 6^-1 mod r (row r's own tooth on the leg).

## Part 1. The mirror family on one leg

### 1.1 Pre-registration and the kernel laws

Above. `twin_cell_iff` (MirrorLegs) decides the case s = 0 (the columns since the last left strike are 0 or -h);
`two_teeth` and `one_tooth` (K47) decide the case t = p. The general s is new.

### 1.2 The strike rule under M_s. PROVED (`row_one_tooth`, `mirror_tooth`)

Row r blocks the pair (x, -x - 2t) on its own tooth (r | x) and on its mirror tooth (r | -x - 2t). In columns:
- own tooth: j = a_r (mod r);
- mirror tooth: j = a_r - (s + h_r) = a_r - t h_r (mod r).

Argument: 6(-j - s) - 1 = -6(j - a_r + s + h_r) + 2(3h_r - 1) - (6a_r - 1), and a row r >= 5 divides 6y iff it divides y.
The two teeth coincide iff r | s + h_r iff r | 3s + 1 = t. Equivalently on numbers: a row on the own tooth is on the
mirror tooth iff it divides 2t, and r is odd. So:
- one tooth iff r | t; at s = 0 (t = 1) no row has one tooth;
- otherwise two teeth, the mirror tooth -t h_r columns from the own tooth (mod r).
C1: rows 5..43, s = -80..80, 1,932 cells, 0 exceptions (M1 confirmed).

### 1.3 The mirrors that keep the leg's open set. PROVED (`keep_open`, `row_moves`; the converse by CRT)

M_s keeps the open set O_c of the leg line at cut c iff every row up to c divides t = 3s + 1, i.e. P | t.
- If: each row r | t has one tooth, so r | x iff r | -x - 2t (`keep_open`).
- Only if: a row r not dividing t moves its tooth: x = -2t is off row r and its partner 0 is on it (`row_moves`). By
  CRT (prior art) there is an x in that class mod r which no other row divides, so an open column goes to a closed
  one.
C2: machines 5..7, 5..11, 5..13, s in -3P..3P: the keeping s are exactly the six with P | 3s + 1 (M5 confirmed).

The isometries of the column line are the translations and the mirrors. A translation keeps O_c iff P | d. So the
leg's own symmetries are exactly T_(mP) and M_u with u = u_0 (mod P), u_0 = -3^-1 mod P.

Fit with session 75, 1.3. The twin symmetries n -> n + jP and n -> -n + jP (`aligned_add_P`, `leg_swap`) act on the
leg line as T_(jP) and M_(-jP), whose t = 1 - 3jP is prime to P. They are not symmetries of O_c; they keep A_0
because M_(-jP) = M_0 T_(jP). The two groups share the translations T_(mP). The twin group adds M_0, which pairs the
legs; the leg group adds M_(u_0), which keeps one leg. M_(u_0) M_0 = T_(-u_0), and u_0 is prime to P, so the two
groups together generate every translation and every mirror.

Conjugation moves alignment sets: T_d M_s T_-d = M_(s - 2d) and M_u M_s M_u = M_(2u - s). So a leg symmetry carries
A_t onto A_t' with t' = t (mod 6P) or t' = 2t_u - t = -t (mod 2P). Membership of j in A_t depends on t mod P only,
and per row A_t excludes exactly the classes {a_r, a_r - t h_r}, which fix t mod r. Hence:
- A_t = A_t' iff t = t' (mod P);
- a leg symmetry carries A_1 onto A_t iff t = +1 or -1 (mod P), the same sign for every row.
C10: machine 5..11, |t| < 3000, the t found are exactly the t = +-1 mod 385, 10 values, 0 exceptions.

### 1.4 The centre of M_s. PROVED (`centre_even`, `centre_odd`, `row_of`, `MirrorLegs.home_open`)

The centre is j = -s/2.
- s even: the centre is a column holding -t, paired with itself.
- s odd: it lies between the columns -(s+1)/2 and -(s-1)/2, which pair with each other and hold -t - 3, -t + 3.

The centre is an alignment for every machine iff s = 0.
- s = 0: it is home.
- s even, s != 0: -t = -6(s/2) - 1 is = 5 mod 6 and is not +-1, so it has a prime factor >= 5, a row of every machine
  from that prime on.
- s odd: the column -(s-1)/2 holds such a number unless s = 1, where the other holds -7.
C3: s in -300..300, only s = 0.

## Part 2. The carry as a mirror move, one row

### 2.1 Pre-registration

Above. `openc_carry` (K47) decides the openness part; the conjugation of mirrors is new algebra.

### 2.2 The carry conjugates the mirrors. PROVED (`carry_num`, `carry_mirror`, `aligned_carry`, `comb_is_carry`)

For every multiplier u = 1 - 6k and every s:
- x(k + u j) = u x(j);
- k + u(-j - s) = -(k + uj) - s', with s' = us - 2k, so 3s' + 1 = u(3s + 1).

The carry of the M_s-partner of j is the M_s'-partner of the carry of j. With u = p*: M_s goes to M_s', t' = p* t.

At a cut c < p:
- the carry keeps both numbers of a pair open or closed together (`aligned_carry`, from `openc_carry`);
- every tooth of row p is the carry of a column (`comb_is_carry`), and under M_s' row p has one tooth
  (`row_one_tooth`, p | t'), so the partner of a tooth is a tooth;
- the carry multiplies by u != 0, so it is one to one.

Hence the alignments about M_s go one to one onto the alignments about M_s' on p's comb.
C4: rows 5..61, s = -50..50, columns -100..100, 324,816 cells, 0 exceptions. C5: eight cases (s = 0, 1, -3, 5, -7),
carried set = comb set in each: 183 = 183 (cut 19, p = 23 and 31), 219 = 219 (cut 31, p = 37 and 97), 187, 184, 210,
295. M2 and M3 confirmed, including the table (s_p, k_p): 5: (-2, 1); 7: (2, -1); 11: (-4, 2); 13: (4, -2);
23: (-8, 4).

### 2.3 At s = 0, in the row's own words. PROVED (`carry_num`, `carry_mirror`)

Row p's teeth are the columns k_p + p* m, and the tooth k_p + p* m holds p* x(m): row p replays the whole leg line
from its own column, at stride p (to the left when p = 5 mod 6). M_(s_p) has centre -s_p/2 = k_p, so it is the
reflection about row p's own column, on numbers the reflection about the row's own number -p*. It pairs tooth m with
tooth -m: the turn M_0 replayed. The twin machine's column n (pair n, -n about M_0) goes to k_p + p* n and k_p - p* n.
Home goes to k_p, the centre, which is an alignment at every cut below p. C6: rows 5..97, m = -50..50, 0 exceptions.

### 2.4 Who can block

Row r blocks the alignment j about M_s at cut c iff r <= c and r divides one of its two numbers: the prime factors of
its two numbers and no others.
- For a carried alignment, the numbers are p* x(j) and p* x(-j - s): row p on both through its one tooth, at every
  cut >= p, and otherwise exactly the blockers of j. At s = 0 these are the blockers of the twin column n (B1,
  `blockers`).
- For an alignment off the comb: no row divides both numbers, since a row on both divides t (`row_one_tooth`) and the
  only row of t = p* is p.

## Part 3. What the moved mirror adds, one row

### 3.1 Pre-registration

Above.

### 3.2 Where the off-comb alignments sit. PROVED (`row_one_tooth`; offsets by algebra)

From row p's own column, the pair at offset d is (x(k_p + d), x(k_p - d)) = (-p* + 6d, -p* - 6d). These are two
numbers placed symmetrically about the row's own number.
- d = 0 (mod p): the comb, the carries of the twin machine (2.2).
- 6|d| < p: both numbers have the sign of -p*, |x| + |y| = 2p. The sum kind: (a, 2p - a), both below 2p.
- 6|d| > p: opposite signs, ||x| - |y|| = 2p. The difference kind: (a, a + 2p) with a = 6|d| - p.

Home sits at offset -k_p. It is of the sum kind iff p = 1 mod 6 (home with 2p - 1, e.g. p = 97: -1 with -193), and of
the difference kind iff p = 5 mod 6 (home with 2p + 1). In columns, same signs exactly on [-s_p, 0] (p = 1 mod 6) or
on (0, -s_p) (p = 5 mod 6).

My pre-registered wording "same sign between home and its image, ends included" is FALSE AS STATED. Instance: p = 5,
column 0, pair (-1, 11); 24 cells in all (both ends, the 12 rows = 5 mod 6 in 5..97).
- Counterpoint: the signed sum x + y = -2p* at every column, so the split is by sign alone.
- Adjudication: refuted at the ends for p = 5 mod 6. The corrected statement holds: C7, 18,423 cells, 0 exceptions;
  C12, offsets d = -60..60 for rows 7..199, 0 exceptions. M4 confirmed with this placement of its ends. Example at
  cut 31, p = 97: the aligned pairs of the sum kind are (-193, -1), (-157, -37), (-151, -43), (-127, -67) and the
  centre (-97, -97).

### 3.3 Two teeth there, and the maps to A_0

Under M_(s_p) every row r != p, r <= c, has two teeth: own tooth x = 0, mirror tooth x = -2p* (mod r), in columns
-p* h_r apart (1.2). In offsets d from k_p the two teeth are d = +-p* 6^-1 (mod r), symmetric about the own column.
There is the same rule on the sum stretch, on the difference stretch and on the comb; the kinds differ only in the
signs of the numbers, never in the residues.

(a) Two mirrors compose to a translation: M_s M_s' = T_(s' - s). PROVED (algebra). So M_s = M_0 T_s: the
M_s-partner of j is the M_0-partner of j + s, the backward walk from home read s columns further along. The
translation T_(k_p) (home to row p's own column) conjugates M_0 to M_(s_p) exactly, sending pairs to pairs, but it
moves the open set to O_c + k_p. Per row it sends the excluded pair {a_r, a_r - h_r} to {a_r + k_p, a_r - h_r + k_p};
this is {a_r, a_r - p* h_r} iff k_p = 0 or (k_p = h_r and p* = -1) mod r. Hence T_(k_p) carries A_0 onto A_(s_p) at
cut c iff p = +1 or -1 mod each row up to c, the sign free row by row. PROVED; C12, 0 exceptions.

My pre-registered wording "iff every row up to the cut divides k_p" is FALSE AS STATED. Instance: cut 5, p = 11
(p* = -11 = -1 mod 5, k_11 = 2 = h_5).
- Counterpoint: when k_p = h_r, the translation swaps row r's own tooth and mirror tooth.
- Adjudication: refuted; the corrected per-row statement holds.

The manager's form is refuted for a general p. Instance: cut 5, p = 7: column 0 is aligned about M_2 (numbers -1,
-13), and its preimage, column 1, is not aligned about M_0 (x(1) = 5).

(b) A second carry: Part 4.

(c) My own, three statements. PROVED.
- No off-comb alignment about M_(s_p) is the image of any carry. A carry by p' lands on p'-comb under a mirror with
  p' | t', and only p divides t = p* (`row_one_tooth`).
- The leg's own symmetries carry A_1 onto A_(p*) iff p* = +-1 mod P_c, one sign for all rows (1.3, C10).
- The row-by-row affine maps mod P_c (CRT) carry A_1 mod P_c onto A_t mod P_c for every t prime to P_c, because the
  affine group mod r moves any two classes onto any two. They keep the residues and scramble the positions; prior
  art (CRT, the wheel), one line.

### 3.4 Prior art

Pairs with a fixed sum beside pairs with a fixed difference: Goldbach 1742; Hardy and Littlewood 1923.

## Part 4. Two rows, and the statement left as a map

### 4.1 Pre-registration

Above.

### 4.2 Two rows. PROVED (`carry_comp`, `carry_mirror`, `aligned_carry`, `comb_is_carry`, `row_one_tooth`)

- Composition: the carry by p then p' is the carry by the product p* p'*, in either order. The multiplier
  u = p* p'* = 1 - 6k with k = k_p' + p'* k_p = k_p + p* k_p'. So M_0 goes to the mirror t = p* p'* (M6 confirmed;
  C4, 0 exceptions).
- Position: the doubly carried twin column n sits at k +- p* p'* n, offsets from the column k holding -p* p'*.
- Teeth: exactly the rows p and p' have one tooth (the rows of t).
- At a cut below both rows, A_t splits into four disjoint parts: the double carries of A_1; the carries by p of the
  alignments about M_(s_p') off the p'-comb; the same with p and p' exchanged; the primitive part, where no row of t
  divides both numbers. In general, A_t at a cut below every row of t is the disjoint union, over the signed divisors
  d of t, of the carries by d of the primitive alignments about M_(t/d).
C8: three pairs of rows. In each the four parts are disjoint and their union is A_t; for example 1416 = 1 + 53 + 55 +
1307 at cut 19 with rows 23, 29. Every source verified.

### 4.3 The ladder. PROVED (`keep_open`, `ladder_top`, `mirror_tooth`)

D is a set of rows, t_D = prod over D of p*. Under M_(t_D) exactly the rows of D have one tooth (1.2). At D = every
row of the machine the mirror keeps O_c and every open column is an alignment (1.3). In each row's own coordinate the
mirror tooth sits -t h_r columns from the own tooth (mod r).

One step, adding p to D (t -> t p*):
- row p: its mirror tooth falls onto its own tooth; the class a_p - t h_p is freed;
- rows of D: unchanged, still one tooth;
- every other row r: its mirror tooth moves from -t h_r to -t p* h_r. The move is -t h_r (p* - 1) = 2 t k_p (mod r),
  so it stays put iff r | k_p (p* = 1 mod r).
- Kept: the alignments in no new mirror tooth. Lost: the open columns that were aligned and sit in a moved mirror
  tooth a_r - t p* h_r (mod r). Added: the open columns that sat only in old mirror teeth (a_r - t h_r, row p's among
  them) and sit in no new one.

Taking p out of D is the same step backwards: row p's mirror tooth reopens at -(t/p*) h_p, and every row outside D
moves its mirror tooth by -2 (t/p*) k_p.

At the top (D = every row), only row p changes. Taking p out loses exactly the open columns in the one class
x = -2t' (mod p), t' = t_D/p*; nothing is added and everything else is kept. Adding p back restores them.
(`ladder_top`; C9: machines 5..11, 5..13, each row, 0 exceptions.)

The ladder runs from M_0 (D empty, the twin machine) to M_(t_D) (the whole open set). At each rung exactly the rows
outside D carry two teeth.

### 4.4 The statement left, as maps and positions

Candidates.
1. "An alignment about M_0, other than home, that no row can block." FALSE AS STATED, decided by the kernel:
   `struck_eventually` (K36, B6) strikes every column n >= 1 in the machine 6n + 1, and the turn gives the same for
   n <= -1.
   - Counterpoint: the meant statement is "no row below its own numbers blocks it".
   - Adjudication: that statement is the twin pair itself (`root_iff_twin`), so the literal reading is refuted and
     the meant one is item 2.
2. As positions. PROVED: column n != 0 is a twin column iff n and -n are both own columns of rows (n = k_p, -n = k_p').
   This uses the carry tree. Every column n != 0 is the carry, by the least row p of x(n), of exactly one column m
   whose number has no row below p; m = 0 exactly at the own columns (C11: 6,000 columns, 0 exceptions; unique
   factorisation). So n is a twin column iff the only carries landing on n and on -n are carries of home.
3. As maps. PROVED: column k_p is a twin column iff the turn-conjugate M_0 M_(s_p) M_0 = M_(-s_p) is also a single
   carry of M_0.
   - The two mirrors have t = p* and t = 2 - p*. Their centres are k_p and -k_p, and their one-tooth rows are the
     rows of t (1.2).
   - M_t is the carry of M_0 by the signed rows of t (`carry_comp`), so M_(s_p) is a single carry by construction.
4. The statement left. OPEN, and equal to the twin statement: for every machine q there is a row p > q whose
   single-row mirror M_(s_p) has a turn-conjugate M_(-s_p) that is again a single carry of M_0. In positions: the
   carry orbit of home (the own columns K) meets its own image under the turn above every q.
   - The object it names: the turn-conjugation t -> 2 - t acting on the carry level of t (the number of signed rows
     in t). Carries multiply t; the turn shifts it by 2.
   - The construction stops exactly where a level-1 t must be sent by t -> 2 - t to a level-1 t.
   - Every other step of the ladder and of the carries is PROVED above.
5. Weaker forms already in hand:
   - at every fixed cut the alignments about M_0 never stop (`aligned_add_P`, `aligned_inside`);
   - the window form is equal (`root_iff_twin`);
   - level 1 against level <= 2 is prior art (Chen 1973), not re-derived.

## 5. Runs

- `work/S/session87.py` (seconds; output in `work/S/session87_out.txt`): C1..C12 as above, every check a comparison of
  two sets or two maps.
- `session86.py` line 28 relabelled: it now prints this run's (1,1)/101.5 beside the manager's in-prefix 89.2/101.5.
- Kernel: `LineSK48Mirror` built alone, one thread, exit 0, empty log. Audit: 588 theorems in 51 files, 0 sorryAx;
  the 14 new theorems are on propext, Classical.choice and Quot.sound (11) or on propext and Quot.sound (`carry_num`,
  `carry_mirror`, `carry_comp`). Output in `work/S/session87_axioms.txt`.

## 6. The ledger of line S, sessions 50 to 87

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
| 73 | A2: the turn n -> P - n exchanges the legs; the aligned columns are symmetric about P/2 | K | `LineSK34Legs.leg_swap`, `leg_swap'`, `aligned_swap` |
| 73 | equal steps at the mirror; k_L(P) = k_L(n - 1) + k_R(P - n) + 1 and its mirror; D(P - n) = D(n - 1); the steps at P - a for aligned a | K | `window_swap`, `steps_mirror`, `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `mirror_steps_aligned` (1 <= n <= P) |
| 73 | an aligned column strictly inside (0, P), t P/5 = 2 mod 5; the first aligned column n* exists, n* < P; k_L(n*) + k_R(n*) <= n* + 1 | K | `aligned_inside`, `first_aligned` (q >= 5), `steps_first_aligned` |
| 73 | n* is the run end of line S's real tuple (class a = 0, real phases), so FW(q) implies n* <= L2(q); the real tuple is the only tuple symmetric under the turn | W | section 2.5 |
| 73 | the averaging identity: sum over v of hits(p, v, U) = 2 \|U\| for every row p > z, so the sum of the row maxima is at least s_big \|U\| | W | section 3.2 |
| 73 | T3 at q = 29 by count: at all 35 phasings of the rows up to z the row maxima above z sum below \|U\| (instance) | N | section 3.2 |
| 74 | in the window zone (6n + 1 < (q + 1)^2) column n >= 1 is aligned iff 6n - 1, 6n + 1 are primes above q; a column aligned for a machine z with its numbers above q and below (z + 1)^2 is aligned for q | K | `LineSK35Descent.open_of_prime_gt`, `descent_open`, `descent_aligned`, `aligned_iff_twin`, `first_aligned_le` |
| 74 | C(q): floor((q + 1)/6) + L2(z') <= L2(q) and z' < q, z' = floor sqrt(6 L2(q) + 1), every prime q >= 7 | W | section 2.6: Rosser–Schoenfeld bounds for q >= 400; exact check 7 <= q < 400, smallest margin 3 |
| 74 | the descent: if the real machine z (6(t0 + L2(z)) + 1 < (z + 1)^2, t0 = floor((q + 1)/6)) has an aligned column in (t0, t0 + L2(z)], then n*(q) <= t0 + L2(z) <= L2(q); FW at z_min(q) (about 1.5 sqrt q) at one tuple implies the mirror line at q | W | section 2.6 (K35 and C(q)) |
| 74 | every tuple is the real tuple seen from an origin t (CRT); e(t - 1) = e(t) + 1 at a non-aligned t, so the overall c* is attained only at aligned origins; the turn adds nothing on n* beyond ±n and M1 | W | sections 2.7, 2.8 |
| 74 | the height lemma: at height h, row p hits U_z beyond its own column only if 6(h + N) + 1 >= p z+ | W | section 2.7 |
| 74 | T3 at q = 31, N = 115, every class: (ii') at 13 phasings, exact near-maximal search with 0 covers at the other 22; FW(31) (instance) | N | section 3 |
| 75 | B1: a column aligned for q and struck for q' is struck by a prime in (q, q'] dividing 6n - 1 or 6n + 1; B5: such a prime is the number itself or the number is at least p (q + 1); B6: every column n >= 1 is struck at the machine 6n + 1 | K | `LineSK36Life.blockers`, `blocker_own_or_large`, `struck_eventually` |
| 75 | a column aligned for z with 6n + 1 < (z + 1)^2 stays aligned for every machine below 6n - 1; at the root machine (z^2 <= 6n + 1 < (z + 1)^2) aligned iff 6n - 1, 6n + 1 prime | K | `unblockable`, `root_iff_twin` |
| 75 | the shift by P keeps the aligned set; the aligned set shrinks as rows are added | K | `aligned_add_P`, `rows_mono`, `aligned_mono` |
| 75 | the symmetries of the aligned set of machine q are n -> +-n + jP (translation by t iff P \| t; reflection about c iff c = 0 mod P) | W | section 1.3 (CRT) |
| 75 | the B2 carry never reaches its own root: (q', sqrt(6 P(q'))] holds a prime for every q' >= 7 | W | section 1.2 (Bertrand) |
| 75 | column n is aligned iff the left leg is open at n and at -n (and at P - n); the product carry controls one leg only | W | section 1.3 |
| 76 | the step T(x) = x^3 - 3x: T(X) -+ 2 = (X -+ 2)(X +- 1)^2, T(X) -+ 1 forms (D5); every level T^k(3t) is 0 mod 6 | K | `LineSK37Curve.T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one`, `six_dvd_T`, `six_dvd_T_three` |
| 76 | a prime p >= 5 dividing X^2 - 1 divides neither T(X) - 1 nor T(X) + 1; along one orbit a row p >= 5 strikes at most one level | K | `step_coprime`, `orbit_coprime` (with `T_modEq`, `orbit_two`, `orbit_neg_two`) |
| 76 | a linear family a m + b is struck by every prime not dividing a: affine constructions decide only the rows of their modulus | K | `linear_live` |
| 76 | row rules D1 (by p mod 24), D2 (by p mod 5) for every row | W | section 2a (reciprocity) |
| 76 | level k: X = T^k(3t) is struck by row p >= 5 iff p = +-1 mod 3^(k+1), with 3^k classes of t per leg; every prime factor of X -+ 1 is = +-1 mod 3^(k+1) | W | section 2a (u + 1/u, cyclic groups of order p -+ 1); re-check k = 3 over rows 5..3000, 0 exceptions |
| 76 | the mean struck classes per row of a family is the number of irreducible factors of its legs (2 when both are irreducible); the share silent on both legs is at most 1 - 1/d, attained iff both legs split completely in one field of degree d | W | section 2b (prior art Chebotarev, Burnside) |
| 76 | on the orbit of t, row p strikes exactly level v_3(r) - 1 when the u-order r of 3t mod p is 3^e or 2 . 3^e (e >= 1), else no level; over all levels 3^a - 1 classes of t | W | section 2d |
| 76 | the Fermat family 2 m^k decides only the rows with (p - 1) \| k, all <= k + 1, below a root above 2^(k/2) | W | section 1d (Bertrand) |
| 76 | the T carry never reaches its root at the level of the family: for k >= 0, t >= 3 a prime factor of T^(k+1)(3) - 1 is a live row below the root of the level-(k+1) column at t | W | section 2d |
| 77 | E1: the turn swaps the legs; T(y^2 - 2) = T(y)^2 - 2; S(S(S(y))) - y = (y - 2)(y + 1)(y^3 + y^2 - 2y - 1)(y^3 - 3y + 1) | K | `LineSK38Cubic.Tc_neg`, `Tc_S`, `S_cycle` |
| 77 | E3: at a struck class x + 2, 3(2 - x) (right) and 2 - x, 3(x + 2) (left) are squares mod p (p != 3); E2: -3(x^2 - 4) is a square | K | `right_squares`, `left_squares`, `right_type`, `left_type` |
| 77 | E4: no row p >= 5 strikes at x = -2..2 mod p | K | `band` |
| 77 | in u: E2 is "u_p lies in the group holding order 9", the first square of E3 is "u_p is a square in its group"; two independent controls | W | section 2 |
| 77 | at a live row the quadratic layer passes (p - 3 - (3/p) - (-3/p))/4 classes per leg | W | section 3 (character sums); re-check over 142 live rows, 0 exceptions |
| 77 | the u-coordinate is global: u_p = eta mod p, eta = (x + sqrt(x^2 - 4))/2; X + 1 = eta^-3 Phi_9(eta), X - 1 = eta^-3 Phi_18(eta); the quadratic layer is abelian (residue classes of p mod 12(9t^2 - 4)), the cube and odd layers are non-abelian | W | section 3 |
| 77 | the unit family x_n = D_n(x): X_n + 1 is composite unless n is a power of 3 (the T-orbit) | W | section 3 (cyclotomic factors) |
| 77 | a column with no row left (every live row up to the root in the band or failing the quadratic layer on both legs) is a twin pair; t <= 60: exactly 1, 2, 5 | W, N | section 4 |
| 78 | G1: T(v + 1/v) = v^3 + v^-3; for x passing E2, u_p is a cube in G iff y^3 - 3y - x has a root mod p, then 3 roots | K, W | `LineSK39CubeLayer.T_unit`; section 2 |
| 78 | G2: in Z/(dn), nk (k prime to 3, 3 \| d) is three times an element iff 3 \| n; a struck u_p is a cube iff 27 \| m | K | `cube_layer` |
| 78 | the discriminant of y^3 - 3y - x is -27(x^2 - 4); a represented row with 4p^2 <= \|D\| is a reduced first coefficient | K | `disc_cubic`, `reduced_first` |
| 78 | G3: the cube layer of a row passing E2 is chi_t(class of p) for a cubic character chi_t of C(-27(9t^2 - 4)); the cube classes are ker chi_t, index 3, containing all classes of order <= 2; chi_t trivial iff x = T(y0) iff eta a cube | W | section 3 (Hasse, ring class fields) |
| 78 | the n-th power layer is abelian over F_n = K(zeta_n)^rho of degree phi(n); binary forms read exactly the layers n = 3 and n = 4; the 9th-power layer is non-abelian over k_t | W | section 4 |
| 78 | rows left after the cube layer: a share 5/9 of L(t) (eta not a cube), 5/24 of the live rows to the root | W | section 5 (Chebotarev) |
| 79 | H1: at a right strike the 2-part of u_p is 1 (a 2^b-th power for every b); at a left strike it is -1 (a 2^b-th power iff 2^(b+1) \| m) | K | `LineSK40FourthLayer.power_layer` |
| 79 | H2: D_4(v + 1/v) = v^4 + v^-4; z^4 - 4z^2 + 2 - x has 4 roots or none (4 \| m), 2 or none (2 exactly dividing m), by u_p a 4th power (a square) | K, W | `D4_unit`, `quartic_split`; section 2 |
| 79 | the 4th-power field M_4 = Q(s, sqrt(2 - x), sqrt(2 + s)) is cyclic over F = Q(sqrt(4 - x^2)), unramified at odd primes, inside the ring class field of conductor 16 | K, W | `norm_two`; section 3 |
| 79 | for live rows passing E2: 4 \| m iff (3/p) = 1 iff p splits in F; the kinds are chi_4 = 1, -1, +-i (h/4, h/4, h/2 classes) | W | section 3 |
| 79 | joint rule: at rows with 4 exactly dividing m passing the squares, the 4th-power layer names one leg and never decides the row; shares 55/288 (some leg) and 5/24 (per leg) | W | section 4 (Chebotarev) |
| 80 | Pocklington row lemma: a^M = 1, a^(M/q) != 1 in F_p, q^e \| M give q^e \| p - 1; d \| M, d not dividing M/q give q^e \| d | K | `LineSK41Crossing.pock_row`, `pock_order` |
| 80 | every prime factor of N above F and N < (F + 1)^2 give N prime; x^3 - 3x - 1 < (x + 1)^4; x^3 - 3x + 1 < ((x - 1)^2 - 1)^2 (x >= 4) | K | `prime_of_large_factors`, `size_left`, `size_right` |
| 80 | J2 for every t: the left number is prime iff a witness a exists for the primes of x + 1 (every striking row = 1 mod (x + 1)^2, above the root); J3 likewise with Lucas sequences for x - 1 | K, W | section 2 (Pocklington; Lehmer, Morrison) |
| 80 | x - 2 = Psi_1^2, x + 2 = Psi_2^2, x + 1 = Psi_3, x - 1 = Psi_6 (cyclotomic values of eta); eta has order 18 or 9 mod every prime factor and cannot serve | W | section 3 |
| 80 | a = 3 serves the 2-part at every odd t ((3/N) = -1); on x + 1 = 4^i: N prime iff 3^((N-1)/2) = -1 mod N; on x - 1 = 2^j (j odd >= 3): N' prime iff ((1 + sqrt-2)/(1 - sqrt-2))^((N'+1)/2) = -1 mod N' | W, N | section 3 (Pepin, Lucas-Lehmer); re-check i <= 11, j <= 23, 0 disagreements |
| 80 | over a twin pair at level k: left_(k+1) prime iff a witness for the single prime R_k; right_(k+1) likewise with L_k; left_(k+1) = 1 mod R_k^2, right_(k+1) = -1 mod L_k^2 | K, W | section 4 |
| 81 | the least f of the 4th-power layer is a function of x mod 2^(v+5), v = max(v_2(x - 2), v_2(x + 2)); exact table: odd x by x mod 8 (4, 2, 4, 1 at 1, 3, 5, 7); x = 0 mod 4: 16; x = 2 mod 4 by side, v and c mod 4 | W, N, K | section 2 (local class field theory; reciprocity certificates per class; `norm_one_two_even`, `norm_one_two_odd`, `norm_one_four` for v >= 7) |
| 81 | B: at 8 \| m, right strike an 8th power, left strike an 8th power iff 16 \| m; C: D_8(z) = x has 8 roots or none | K, W | `power_layer`, `D8_unit`, `D8_comp`; section 3 |
| 81 | the 8th-power layer: cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)) (H8), group C8 ⋊ (Z/8)^* over Q; 8 \| m iff p splits completely in F_8 | W | section 3 |
| 81 | no abelian extension of Q(sqrt 2), F, Q(sqrt(-2D)) or any quadratic field disjoint from M_8 F_8 reads the 8th-power layer; it is read by the ring class group of F_8 over Z[sqrt 2], conductor dividing 32 | K, W | `comm_eight`, `comm_four`; section 4 |
| 81 | 2-part rule at every level: the 2-power layers decide a row iff u_2 != +-1; shares 215/1152 (some leg), 55/288 (per leg) after the 8th power; 5/27 after all 2-power layers | W | section 5 |
| 82 | slack of disjoint row groups is superadditive: disjoint groups with total forced slack > delta exclude every cover of U | K | `LineSK43LocalSlack.slack_superadd`; section 3 |
| 82 | for coprime p, p' with N < p p', a column of [1, N] is fixed by its classes; two rows above z share at most 4 columns; a group of g rows has forced slack <= 4 C(g, 2); groups of size <= g need delta < 2(g - 1) r | K, W | `crt_once`, `pair_cap`, `pair_cap4`; section 3 |
| 82 | (K) at q = 31: the least sets are 6 pairs, the same at the 4 phasings, which are one configuration under x -> x - 1 and x -> 116 - x; (11, 13) by slack alone (forced slack 2 > delta = 1); sigma(11, 13) > delta at all 22 phasings with delta >= 0 | N | section 2 (`work/S/session82.py`) |
| 83 | averaging identity: sum over the p phases of hits(p, v, U) = 2 \|U\|; delta >= (s_big - 1)\|U\| at every phasing; groups of size <= g carry <= 2(g - 1) r | K | `LineSK44OddLayers.avg_hits`, `group_cap`; Part 1 |
| 83 | size of (K_q, g): (s_big - 1) mean\|U\| / (2r) ~ 2(2 ln 2 - 1) ln q; for each fixed g, (K_q, g) with cut floor(sqrt N) fails for all q >= q0(g); the cut-moved variant survives the size argument | W | Part 1, 1.2-1.3 (Mertens, PNT) |
| 83 | A, B: at a strike u is a 3^b-th power iff 3^(b+2) \| m; T(T(w)) = x has 9 roots or none | K, W | `power_layer`, `D9_unit`; 2.2 |
| 83 | 9th-power layer: cyclic of order 9 over the sextic CM field F_9 = Q(zeta_9)^+(sqrt(-3D)) (x != T(y)); no quadratic field reads it; at x = T(3t') it is the cube layer of t' | W | 2.2 |
| 83 | C, C': a struck u is an l^b-th power for every l >= 5; D_5(y) = x has 5 roots or none; 5-layer cyclic over the quartic CM field F_5 (x != D_5(y)); no quadratic field reads any l-layer, l >= 5 | K, W | `power_layer`, `D5_unit`; 2.3 |
| 83 | n \| m iff p splits completely in F_n; the odd towers never name a leg; all towers together leave exactly the striking rows; shares 41/243, 1/6, 2/15, 19/144; l-tower factor (l^2 - l - 1)/(l^2 - 1) | K, W | `l_tower`, `three_shares`; 2.4 |
| 84 | raising the cut never raises delta: D(q, z') is non-increasing; D(q, q) < 0 iff FW(q); D(q, z') < 0 at any cut gives FW(q); floor: FW(q) gives \|U'\| > r' at every phasing and cut | K, W | `LineSK45Cut.cut_raise`, `hits_mono`; Part 1, 1.2 |
| 84 | delta' = E - (1 - s')\|U'\| (E = total excess of the maxima over their means); s' >= 1 gives delta' >= 0, so z_c(q) >= z_1(q) = q^(0.6065 + o(1)); mean part ~ (1 - 2 ln(1/theta)) q/theta^2 at cut q^theta | K, W | `avg_hits`, `count_floor`; 1.3 |
| 84 | (Z_f): z_c(q) <= f(q) implies FW(q) and is strictly stronger; it needs f(q) >= z_1(q) | W | 1.5 |
| 84 | least deciding prime of a row = least l \| m whose l-part differs from a strike's; <= m/18 (<= m/54 at x = T(y0) past the cube); = m/18 on the rows m = 18l passing squares and cube | K, W | `deciding_bound`; Part 2, 2.2 |
| 85 | flip lambda(pN) = -lambda(N); lambda multiplicative; carry sigma(n) = lambda(p(6n-1)) lambda(p(6n+1)); sigma(n) = lambda(36n^2 - 1); comb signs -lambda(m) lambda(pm +- 2); no row divides both members | K | `LineSK46Sign.liou_flip`, `liou_mul`, `carry`, `no_double`; Part 1 |
| 85 | one row's visible sign: mean (p-3)/(p+1) over a full period, against ((p-1)/(p+1))^2 for independent legs; covariance -4/(p+1)^2 | W | 1.4 |
| 85 | Omega(N) <= 2 when every prime factor exceeds c and N < c^3; on members in (c, c^3): 2T = \|U\| + sum_U sigma - 2 S2, so a twin column in I iff sum_U sigma > 2 S2 - \|U\| (equal statement) | K, W | `omega_le_two`, `pow_le_prod`; 2.2-2.6 |
| 85 | sign recursion across the cut: S(F; c) = S(F; c+) - S(F_A^p; c) - S(F_B^p; c), closing on pairs of linear forms of determinant 12 (M(u, v): uB - vA = 2); S1, S2 = sums of twin-type counts of M(u, v) | K, W | `det_comb`, `liou_flip`; 3.5 |
| 86 | the open-sign F_c is multiplicative (0 at rows <= c, -1 at other primes); a row p > c keeps openness at c, flips F_c, keeps the pair sign; a row 5 <= p <= c closes pN | K | `LineSK47Carry.Fc_mul`, `openc_carry`, `Fc_flip`, `Fc_carry`, `open_fail`; 1.2-1.3 |
| 86 | the carry above the cut: n -> p(6n - 1) maps U_c(I) one to one onto the comb of p in the open set at c of the gap-2p machine on pI, sign kept, kinds one gear up | K, W | 1.3 |
| 86 | in the gap-2p machine row p has one tooth, every other row two; the machine pairs column n with n + (p -+ 1)/3 by p mod 6; over a full period its open count is exactly p times its comb's | K, W | `one_tooth`, `two_teeth`; 1.4 |
| 86 | p[p \| a] = 1 + sum_j e(ja/p): sum over p of p times the comb sum = three-number sum + twisted correlations at j/p; the statement left is equal to 85's, with margin exactly 2T/\|U\|; at phase zero T = \|U\| - (struck by rows in (c, q]); hits H = S1 + 2S2 + b | W | 3.2-4.4 |
| 87 | strike rule under M_s (x -> -x - 2t, t = 3s + 1): row r's own tooth a_r = 6^-1, mirror tooth a_r - t h_r (mod r); one tooth iff r \| t; a row on both numbers of a pair divides t | K | `LineSK48Mirror.row_one_tooth`, `mirror_tooth`; 1.2 |
| 87 | M_s keeps the leg's open set at cut c iff every row <= c divides t (if: kernel; only if: CRT); the leg's symmetries are T_(mP) and these mirrors; with the twin symmetries they generate every translation and mirror; A_t = A_t' iff t = t' mod P; leg symmetries carry A_1 onto A_t iff t = +-1 mod P, one sign | K, W | `keep_open`, `row_moves`; 1.3 |
| 87 | the centre of M_s is an alignment at every cut iff s = 0 | K | `centre_even`, `centre_odd`, `row_of`, `MirrorLegs.home_open`; 1.4 |
| 87 | the carry by u = 1 - 6k conjugates M_s to M_s', 3s' + 1 = u(3s + 1), for every s; carries compose to the carry by the product, in either order; at a cut below p the carry by p* maps the alignments about M_s one to one onto those about M_s' on p's comb | K | `carry_num`, `carry_mirror`, `carry_comp`, `aligned_carry`, `comb_is_carry`; 2.2, 4.2 |
| 87 | row p replays the leg line from its own column k_p: tooth k_p + p* m holds p* x(m); M_(s_p) is the reflection about k_p (about the number -p*), pairing tooth m with -m; the carried twin column n sits at k_p +- p* n | K, W | `carry_num`, `carry_mirror`; 2.3 |
| 87 | about M_(s_p) the pair at offset d from k_p is (-p* + 6d, -p* - 6d): sum kind (same signs, \|x\| + \|y\| = 2p) iff 6\|d\| < p, difference kind (2p apart) otherwise, comb iff p \| d; home is of the sum kind iff p = 1 mod 6; no off-comb alignment is the image of a carry | K, W | `row_one_tooth`; 3.2, 3.3(c) |
| 87 | M_s M_s' = T_(s' - s); T_(k_p) conjugates M_0 to M_(s_p) and carries A_0 onto A_(s_p) at cut c iff p = +-1 mod each row <= c (sign free per row) | W | 3.3(a); C12 |
| 87 | at a cut below every row of t, A_t is the disjoint union over the signed divisors d of t of the carries by d of the primitive alignments about M_(t/d) | K, W | `comb_is_carry`, `aligned_carry`, `row_one_tooth`; 4.2 |
| 87 | ladder: adding p to D (t -> t p*) puts row p's mirror tooth on its own tooth, keeps the rows of D, moves every other row's mirror tooth by 2 t k_p (mod r); at the top (D = every row) taking p out loses exactly the open columns in x = -2t' (mod p), nothing else | K, W | `ladder_top`, `keep_open`; 4.3 |
| 87 | column n != 0 is a twin column iff n and -n are own columns of rows iff (n = k_p) the turn-conjugate M_(-s_p) (t = 2 - p*) of M_(s_p) is a single carry of M_0; every column n != 0 is the carry by its least row of one column with no smaller row | W | 4.4 (K36 `root_iff_twin`, `struck_eventually`; unique factorisation) |

FALSE AS STATED this session:
1. My pre-registered "about M_(s_p) the two numbers have the same sign between home and its image, ends included".
   Instance: p = 5, column 0, pair (-1, 11); 24 cells (both ends at the 12 rows = 5 mod 6 in 5..97). Counterpoint:
   x + y = -2p* at every column, so the split is by sign alone. Adjudication: refuted at the ends for p = 5 mod 6; the
   corrected statement (sum kind iff 6|d| < p) holds with 0 exceptions.
2. My pre-registered "T_(k_p) carries A_0 onto A_(s_p) iff every row up to the cut divides k_p". Instance: cut 5,
   p = 11 (k_11 = 2 = h_5, p* = -1 mod 5). Counterpoint: at k_p = h_r the translation swaps row r's two teeth.
   Adjudication: refuted; the corrected per-row statement (p = +-1 mod each row) holds with 0 exceptions. The
   manager's reading "the backward walk read s_p columns along carries A_0 onto A_(s_p)" is refuted in general:
   instance cut 5, p = 7, column 0 aligned about M_2 (-1, -13) while column 1 is not aligned about M_0 (x(1) = 5).
3. "An alignment about M_0, other than home, that no row can block": refuted by `struck_eventually` (every column
   n >= 1 is struck in the machine 6n + 1). Counterpoint: the meant reading is "no row below its own numbers blocks it".
   Adjudication: that reading is the twin pair (`root_iff_twin`), carried as candidate 4.4(4).

## 7. Where line S stands

PROVED in the kernel this session: `LineSK48Mirror` (14 theorems). The kernel holds 588 theorems in 51 files.
- On one leg the mirrors M_s form one family, indexed by t = 3s + 1. The rows of t have one tooth and every other row
  two, the mirror tooth -t h_r from the own tooth. The carry by p moves M_s to M_(p* s) (in t), onto p's comb, one to
  one, for every s.
- Row p replays the leg line from its own column; M_(s_p) is the reflection about the row's own number.
- A_t is built from primitive parts by carries. The ladder of t from 1 to t_D runs from the twin machine to the whole
  open set, each rung moving the mirror teeth of the rows outside D by 2 t k_p.
- The statement left, OPEN and equal to the twin statement: above every q, a row p whose turn-conjugate mirror
  M_0 M_(s_p) M_0 (t = 2 - p*) is again a single carry of M_0. The construction stops at the action of
  t -> 2 - t on the carry level of t.
- OPEN on the tree, not worked here: the matched comparison of session 86, (Z1), (Z2), FW(q).

## 8. Next test (proposal)

The turn-conjugate as its own object. For a single-row mirror M_(s_p), the conjugate M_(-s_p) has t = 2 - p*, and its
one-tooth rows r are the rows with p* = 2 mod r. In the row's own coordinate this is k_p = -a_r (mod r): -k_p sits on
row r's own tooth. Build, for one row r first, the map p -> (the position of -k_p in row r's replay of the leg line,
the tooth index m with -k_p = k_r + r* m). Ask which positions m the carry structure of 2.3 allows when k_p is itself
an own column, and whether a rule on (k_p, m) holds for every r. Argument first; a check over rows to a few thousand
only as a check.

## 9. Prior art

- Goldbach 1742; Hardy and Littlewood 1923 (pairs with a fixed sum, pairs with a fixed difference).
- The Chinese remainder theorem (the converse in 1.3; the row-by-row affine maps in 3.3(c)).
- Chen 1973 (level 1 against level <= 2; not re-derived).

