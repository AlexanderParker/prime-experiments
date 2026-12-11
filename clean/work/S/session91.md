# Session 91, line S: the climb, up by the level step and down by the walk

PRE-REGISTRATION (written before the check script ran)

Frame. Leg line: column j holds 6j - 1; home is column 0; the turn sends j to -j. Signed row r*, own column
k_r = -(r* - 1)/6 (it holds -r*; its turn -k_r holds r* - 2). Arrow r -> r' iff r' | r* - 2, i.e. iff the comb of r'
passes through -k_r. Twin base at column n: X = 6n, L = X - 1 (own column k_L = n), R = X + 1 (own column k_R = -n).
Level image: column m = 36n^3 - 3n holds N = T(X) - 1 = 6m - 1; its turn -m holds -N' with N' = T(X) + 1. So the
image is the turn pair {u, 2 - u} with u = -N, 2 - u = N'.

Part 1. Predictions.
- P1 (F1, the step-one law). For a row p of N write -N = p* c with c = 1 - 6t. Then t is the tooth of p's comb that
  carries the image column: m = k_p + p* t. Claim, for every twin base and every row p of N:
  - L is an arrow of p iff 12t = -1 (mod L);
  - R is an arrow of p iff 4t = 1 (mod R).
  For a row s of N', write N' = s* c' with c' = 1 - 6t', so -m = k_s + s* t'. Then:
  - L iff 4t' = 1 (mod L);
  - R iff 12t' = -1 (mod R).
  Underneath it, a general law: for u = p* c with c = 1 - 6t and a row r not on c, r | p* - 2 iff r | 12t - (2 - u).
  Equivalent column form, with no image in it: L is an arrow of p iff k_p = -n (mod L); R iff k_p = n (mod R).
  F1's cofactor form follows. Twin bases to column 3000: 0 exceptions.
- P2. Every row p of a level-k image has p* = 1 (mod 2 * 3^(k+1)), so its own column k_p = 0 (mod 3^k). Levels 1 and
  2 on the bases of P1: 0 exceptions.
- P3 (F2). The roots of y^3 - 3y -+ 1 are y = u + 1/u with u of order 18 or 9. The maps y -> 2 - y^2 and y -> y^2 - 2
  are u -> -u^2 and u -> u^2, which permute each set of three in one 3-cycle. In offsets d = n - k_p from p's own
  column (y = 6d + 1 mod p), the left map is d -> -2d(1 + 3d). Rows to 20,000: 0 exceptions.
- P4. For one row p, the base columns whose image p strikes are n = y_i/6 (mod p), three classes per leg. The base
  classes p is excluded from are n = +-k_p (mod p): p's own tooth and its turn. The arrow rows r of p have their
  teeth through -k_p. Example row: 19.

Part 2. Predictions. Column 2: row 19 of 1691 is the upper member of (17, 19), so the walk has length 0. Its base
class: X = 12 is a root of y^3 - 3y - 1 mod 19; the other roots are 10 and 16. Column 23: the level-1 rows 2627657 (N,
prime), 1459 and 1801 (N' = 1459 * 1801) end on (5, 7) and (29, 31). At level 2 some row's walk ends on (1301, 1303).
Which row, and at which step, is the test.

Part 3. Predictions. The climb statement C: "from every twin pair some level of its orbit has a row whose walk ends on
a larger twin pair". The kernel does not decide it: `walk_ends` gives an end, and no law in hand places that end above a given row.
C implies the twin statement by induction from (5, 7), and the twin statement is not known to imply C, so C is
stronger. Column 87 (521, 523) at level 3: trial division by the candidates d = +-1 (mod 162) up to 10^9. These are
the only possible rows, by P2 at k = 3 with p* = 1 (mod 162). Prediction: at least one row is found on the two level-3
numbers together. Whether a found row climbs is the test. A row found that does not climb refutes nothing in C.
Part 4: the statement left and the next test.

Refuted by any exception to P1..P4. The first child to open if P1 fails: the exact residue of the image mod L and R.

Whether the kernel laws decide these, before working them:
- P1: `carry_arrow` (K51) needs r | 2 - u as a hypothesis and reads arrows of u, not of the row p. The general law
  is a new arrangement, used as the first step of the climb. The residues of N and N' mod L and R are `T_add_two`
  and `T_sub_two` (K37).
- P2: session 76's class (written), read in columns.
- P3: Galois theory of the cyclic cubic, written.
- C: not decided.

STATUS. P1 to P4 hold with 0 exceptions, and F1 to F4 are confirmed.
- The step-one law is PROVED in the kernel for every twin base and every row of the image (`LineSK52Climb`,
  8 theorems). Its column form is that L is an arrow of p iff k_p = -n (mod L), and R iff k_p = n (mod R).
- A row of a level-k image has its own column on a multiple of 3^k (`level_own_column`).
- The up-step in exact form: a row p meets the orbit of X at exactly one level, fixed by the order of u (X = u + 1/u)
  mod p, and the base is level 0 (session 76's proof read per column; 116,800 cells, 0 exceptions).
- Column 2 climbs at level 1 through 19, a twin member. Column 23 does not climb at level 1. It climbs at level 2
  twice: through 1621, a twin member, and through a 17-digit row whose arrow is 1301. Column 87 does not climb at
  levels 1 and 2. At level 3, with rows sought by trial division to 10^9, no climb was found.
- Two bounded forms of the climb are FALSE AS STATED. The climb statement C stays OPEN and implies the twin statement.

## Part 1. The first step down, in exact form

### 1.1 Pre-registration and the kernel laws

Above. `carry_arrow` (K51) reads arrows of the multiplier u given r | 2 - u; the step-one law reads arrows of a row p
of u and is a new arrangement. It is used as the climb's first step.

### 1.2 The step-one law. PROVED (`step_one_arrow`, `step_one_N_left`, `step_one_N_right`, `step_one_N'_left`, `step_one_N'_right`)

**General law.** Let u = p* c with c = 1 - 6t, and let r be a row not on c. Then (p* - 2) c = 12t - (2 - u), so

  r is an arrow of p  iff  r | 12t - (2 - u).

The image column holds -u; it is m = k_p + p* t. This is the carry rule of session 87 (k_(p* c) = k_p + p* k_c):
the image sits on tooth t of p's comb, at offset p* t from p's own column.

**At a twin base.** The image is the turn pair {u, 2 - u} with u = -N and 2 - u = N'. The partner's residues at the
base rows come from K37's two factorisations:
- N' = T(X) + 1 = -1 (mod L), because T(X) + 2 = (X + 2) L^2;
- N' = 3 (mod R), because T(X) - 2 = (X - 2) R^2.
So, for a row p of N at tooth t (m = k_p + p* t):
- L is an arrow of p iff 12t = -1 (mod L);
- R is an arrow of p iff 12t = 3, i.e. 4t = 1 (mod R).
For a row s of N' (N' = s* c', c' = 1 - 6t', image partner column -m = k_s + s* t'), 2 - N' = -N is 3 mod L and -1 mod
R:
- L is an arrow of s iff 4t' = 1 (mod L);
- R is an arrow of s iff 12t' = -1 (mod R).
The hypothesis "r not on c" is supplied by `step_coprime`: a base row is on neither image number.

**F1 is this law.** With c# = -eps c = 1 - 6t:
- 12t = -1 (mod L) iff c# = 3/2 iff c = -3 eps/2 (mod L);
- 4t = 1 (mod R) iff c# = -1/2 iff c = eps/2 (mod R);
- for N', c'# = eps c', and the two conditions become c' = -eps/2 (mod L) and c' = 3 eps/2 (mod R).

**Column form, with no image in it.** L = 6n - 1 has own column k_L = n, and R = 6n + 1 has k_R = -n. The arrow
r -> L means L | p* - 2 = -6k_p - 1, so:
- L is an arrow of p iff k_p = -n (mod L): p's own column sits on the turn of L's tooth;
- R is an arrow of p iff k_p = n (mod R).
The step-one law is this condition carried through the image column (m = k_p + p* t, 6m = T(X) = -2 mod L).

**Against K49 `partner_strike`.** An arrow r of p strikes the image's partner N' iff r | t (`carry_arrow` with
s = c), i.e. iff m = k_p (mod p r). The base rows never strike the partner (`step_coprime`). When they are arrows of p
they sit at the fixed nonzero teeth t = -1/12 (mod L) and t = 1/4 (mod R) of p's comb, read from the image column.

C1 of the script: 314 twin bases to column 3000, 1,535 rows, three forms each (tooth, own column, cofactor), 0
exceptions.

### 1.3 Own columns of level rows. PROVED (`level_own_column`; the class is session 76, written)

A row p of a level-k image has p = +-1 (mod 3^(k+1)) (session 76), and p* = 1 (mod 6). The class -1 would give
p* = 2 (mod 3). So p* = 1 (mod 2 * 3^(k+1)) and k_p = -(p* - 1)/6 = 0 (mod 3^k). Every row of level k has its own
column on a multiple of 3^k. Checks:
- level 1: own columns on multiples of 3, 1,535 rows;
- level 2: multiples of 9, 98 rows;
- level 3: the four rows found at column 87 (k = 945, 10935, 17874, -78651), all multiples of 27.
It is also the sieve for Part 3's trial division (candidates = +-1 mod 162 at level 3).

### 1.4 The root orbits. PROVED (written; prior art: the Galois group of the cyclic cubic of conductor 9)

For p = +-1 (mod 9), the roots of y^3 - 3y - 1 are y = u + 1/u with u of order 18, and the roots of y^3 - 3y + 1 have
u of order 9 (session 76, step 4).
- The map y -> y^2 - 2 is u -> u^2. Squaring permutes the three pairs {u, 1/u} of order 9 in one 3-cycle, because 2
  generates (Z/9)* / {+-1}.
- The map y -> 2 - y^2 is u -> -u^2 = u^11 on order 18. Multiplication by 11 cycles (Z/18)* / {+-1} as 1 -> 7 -> 5 -> 1.
In offsets d = n - k_p from p's own column (6k_p = 1 mod p, so y = 6n = 6d + 1 mod p), the left map is
d -> -2d(1 + 3d). C3: 1,494 cubics, rows below 20,000, 0 exceptions.

### 1.5 One row on the leg line: row 19

Own column k_19 = -3 = 16 (mod 19). Offsets d = n - k_19 (mod 19):

| what | base columns n (mod 19) | offsets d from k_19 |
|---|---|---|
| p's own tooth (p = L at the base) | 16 | 0 |
| its turn (p = R at the base) | 3 | 6 |
| left roots (19 on N): y = 10, 12, 16 | 8, 2, 9 | 11, 5, 12, a 3-cycle of d -> -2d(1 + 3d) |
| right roots (19 on N'): y = 3, 7, 9 | 10, 17, 11 | 13, 1, 14 |

The only arrow of 19 is 17; its teeth run through -k_19 = 3 (mod 17).
- The root classes live mod p; the arrow classes live mod r. On the leg line they meet only through the base column
  n, by the Chinese remainder theorem.
- No law ties a root class mod p to an arrow class mod r (session 90, 4.3(c)), with one exception: the arrow is a base
  row, r = L or R. Then the step-one law fixes the class, k_p = -+n (mod r).
- Base column 2 lies in the left class 2, so 19 is on 1691. Base column 87 = 11 (mod 19) lies in the right class 11,
  so 19 is on N' at column 87 too (Part 2).

## Part 2. One climb at a time

### 2.1 Column 2, (11, 13): climbs at level 1, length 0

Image column 282: N = 1691 = 19 * 89, N' = 1693 prime.

| row | on | own column | tooth t | arrows | walk |
|---|---|---|---|---|---|
| 19 | N | -3 | 15 | 17 | 19 is the upper member of (17, 19): length 0, above L = 11 |
| 89 | N | 15 | -3 | 7, 13 | 4t - 1 = -13: R is an arrow (step-one law), walks back |
| 1693 | N' | -282 | 0 | 19, 89 | through 19: length 1 |

Mechanism: base column 2 lies in 19's left root class (offset 5 from k_19). Equivalently u_12 has order 18 mod 19,
so 19 is a row of level 1. And 19 is a twin member. For a prime image N' the arrows are the rows of N (N'* - 2 = N),
so 1693 inherits 19.

### 2.2 Column 23, (137, 139)

**Level 1** (column 437943): N = 2627657 is prime and N' = 1459 * 1801.
- N's arrows are the rows of N': 1459 and 1801.
- 1459 -> 31, 47. 1801 -> 7, 257. 47 -> 7. 257 -> 7, 37. 37 -> 5, 7.
- Ends: (5, 7) and (29, 31).

What stops level 1:
- Every arrow off a twin member goes down (K50 `arrow_down_one`, `arrow_down_five`). So a walk ends above 137 only if
  it meets a twin member above 137.
- The rows of the walk tree above 137 are 2627657, 1801, 1459 and 257. None is a twin member: 2627655 and 2627659,
  1799 and 1803, 1457 and 1461, 255 and 259 are all composite.
- Neither base row is an arrow of any image row; for 1459 and 1801 the tooth t misses -1/12 mod 137 and 1/4 mod 139.

**Level 2:** rows 541 and 33535844961390557 (N); 109, 1621 and 102682635161851 (N').
- 1621 is the upper member of (1619, 1621): length 0. Its own column is -270, a multiple of 9.
- By the order law (Part 3), u_138 has order 27 mod 1621, so 1621 meets the orbit at level 2 on the + side.
- 33535844961390557 has arrows 23, 101, 1301, 59221 and 187373. 1301 is the lower member of (1301, 1303): length 1.
- 541 -> 7, 11; 109 -> 107; 102682635161851 -> 59, 487, 3573683053. These end on pairs up to (59, 61).
So level 2 climbs at a twin member of the image (as at column 2) and also one step down from a non-twin row.

## Part 3. The climb statement

### 3.1 Pre-registration and what the kernel decides

Above. C: "from every twin pair some level of its orbit has a row whose walk ends on a larger twin pair". The kernel
does not decide it. `walk_ends` gives an end, and no proved law places that end above L. C implies the twin
statement: from (5, 7), C gives a larger twin pair, and repeating gives infinitely many (written). The twin statement
is not known to imply C, since infinitely many twin pairs need not be reachable from a given orbit. So C is at least
as strong as the twin statement, and stronger as far as the laws in hand show.

### 3.2 The up-step in exact form: the order law (written; session 76's proof read per column)

Write X = u + 1/u, with u in F_p* or in the norm-one group of F_(p^2). T(u + 1/u) = u^3 + u^-3, so T_k(X) = u^(3^k) +
u^(-3^k). Session 76, steps 4 and 5, read for one X:
- p | T_k(X) - 1 iff u has order 2 * 3^(k+1);
- p | T_k(X) + 1 iff u has order 3^(k+1).
Level 0 is the base: X - 1 (order 6) and X + 1 (order 3).
So a row meets the orbit of X at most once, at the level its order fixes. That is `step_coprime` and
`orbit_coprime` in one line. The rows open to the climb from X are exactly the rows at which u_X has order 3^j or
2 * 3^j with j >= 2. C1 of `session91_order.py`: twin bases to column 199, rows below 2,500, levels 0..7: 116,800
cells, 294 meetings, 0 exceptions.

C in this form: for every twin base X, some row p at which u_X has order 3^j or 2 * 3^j (j >= 2) has a walk ending on
a twin pair above L. The length-0 case: some twin member P > L at which u_X has 3-power order, or twice a 3-power.

### 3.3 Test case: column 87, (521, 523)

- Level 1: N = 71 * 109 * 18379, N' = 19^3 * 89 * 233. Ends: (5, 7), (11, 13), (17, 19), (71, 73), (107, 109). No climb.
- Level 2: N is a 25-digit prime, with arrows 701, 626723 and 6549777264437101. N' = 701 * 626723 * 6549777264437101.
  Ends reach up to (311, 313). No climb.
- Level 3 (74-digit numbers). Trial division by the candidates d = +-1 (mod 162) to 10^9:
  - rows 5669, 65609 and 107243 on N', and 471907 on N;
  - their ends: (5, 7), (11, 13), (107, 109), (101, 103), (239, 241), (17, 19), (137, 139). None is above 521.
  - N' = 5669 * 65609 * 107243 * q with q a 60-digit prime (a primality test, not a factoring). q is a row of level 3.
    Trial division of q* - 2 to 10^7 gives the arrow 757 (757 -> 5, 151; ends (5, 7), (149, 151)) and a 57-digit
    composite rest.
  - N has a 68-digit composite rest with no row below 10^9.
- Result at these bounds: no climb at level 3 is found. The unsplit rests (57 and 68 digits) are not walked.

### 3.4 FALSE AS STATED

- (C1) "Level 1 of every twin pair climbs." Instance: column 23, where all four rows of the level-1 walk tree above
  137 are not twin members (2.2).
  - Counterpoint: 197 of 314 bases to column 3000 climb at level 1 (shortest walk lengths: 0 at 126, 1 at 54, 2 at 15,
    3 at 1, 4 at 1), and column 23 climbs at level 2.
  - Adjudication: refuted. The fixed-level form fails; C with "some level" survives OPEN.
- (C2) "Some level <= 2 of every twin pair climbs." Instance: column 87, levels 1 and 2 fully split (3.3).
  - Counterpoint: the level-3 numbers are only partly split.
  - Adjudication: refuted. Any form with a fixed bound on the level needs its own instance, and C survives OPEN.
- C itself: not refuted. Column 87 at level 3 found no climb within the stated bounds, and a bounded search refutes
  nothing in C.

## Part 4. The statement left

- PROVED this session: the first step down (step-one law), and own columns of level-k rows on multiples of 3^k.
- Written: the root orbits, and the order law as the exact up-step.
- The climb runs up through rows where u_X has 3-power order (or twice one), and down along arrows that go down. It
  rises above L exactly when the walk meets a twin member above L.
- The statement left, OPEN: C in order form, "for every twin base X some row p at which u_X has order 3^j or 2 * 3^j
  (j >= 2) has a walk ending on a twin pair above L". It implies the twin statement. Its length-0 core asks for a twin
  member P > L at which u_X has such an order.

## 5. Runs

- `work/S/session91.py` (sympy; output `session91_out.txt`, about a minute): P1, P2, P3, P4, the climbs at columns 2,
  23 and 87 to level 2, and F3.
- `work/S/session91_order.py` (output `session91_order_out.txt`): the order law.
- `work/S/session91_level3.py` (bound 10^9; output `session91_level3_out.txt`): the column 87 level-3 trial division.
- `work/S/session91_walkbig.py` (bound 10^7; output `session91_walkbig_out.txt`): the 60-digit row's arrows.
- Kernel: `LineSK52Climb` (8 theorems), built alone on one thread after checking every name.
  - The first build hung 580 s with no message. Prefix builds placed the hang in `level_own_column`: a `rfl` on an
    integer gcd. It was replaced by the explicit Bezout pair (1 * 3 + 1 * (-2) = 1).
  - The second build showed two slips (a reversed equation, an unpassed hypothesis); fixed.
  - Third build: exit 0, empty log.
  - Audit: 649 theorems in 55 files, 0 sorryAx. Output in `work/S/session91_axioms.txt`.
- Session 90 corrected at line 239 as the manager asked: the five rows that walk back are named, and the count 64 is
  of rows up to the sieve bound (71 rows in all).

## 6. The ledger of line S, sessions 50 to 91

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
| 88 | the turn sends row p's own column into row r's replay iff r \| p* - 2, at the tooth m with p* = 2 + r* x(m), offset r* m = (p* + r* - 2)/6 from k_r; m = 0 iff p* + r* = 2 (twin pair) | K | `LineSK49Turn.own_turn`, `own_turn_lands`, `own_turn_zero`; 1.2 |
| 88 | along row r's replay the turn partner of tooth m (number -r* x(m) - 2) is never struck by r and is struck by r' != r iff m = a_r' - h_r'/r* (mod r') | K | `partner_never`, `partner_index`, `index_tooth`, `partner_strike`; 1.3 |
| 88 | cofactor pair (x, -v x - 2) open at cut c iff (x, -x - 2 tau) is, tau = iota(v) (1/v at rows not dividing v, 0 at rows dividing v); for v with no row <= c the tooth pair (v x, -v x - 2) has pattern A_(1/v); the class 1/v is realised by one class of s mod P_c (t = 3s + 1), centres at -t, carried by v to home's class | K | `cofactor_pair`, `turn_pair`, `openc_umul`, `index_exists`; 1.4 |
| 88 | home aligned about A_t at cut c iff no row <= c divides 2t - 1 iff none divides 2 - iota(t); tooth 0 of r: turn partner r* - 2, blocked exactly by the prime factors of r* - 2 (the rows whose replay receives k_r under the turn); at cut r - 1 open iff r* = -r and r + 2 prime | K, W | `home_aligned`, `home_inverse`, `own_turn_lands`; 1.5, 4.3(a) |
| 88 | link line of rows r, r': r* m + r'* m' = D = (r* + r'* - 2)/6, equivalently r* x(m) + r'* x(m') = -2; solutions step by (r'*, -r*); (0, 0) iff D = 0 (twin pair) | K | `link_line`, `link_iff`, `link_defect`, `link_base`, `link_step`, `coprime_rows`; 2.2 |
| 88 | on a link line row r strikes only the r-tooth and r' only the r'-tooth; every other row strikes in exactly two classes mod itself, one per side, never both | K, W | `no_both`, `partner_never`; 2.3 |
| 88 | the linked offsets o = r* m, o' = r'* m' are the CRT halves of D: o + o' = D, o = 0 (r), o = D (r'), o' = D (r), o' = 0 (r') | K | `link_halves`; 2.4 |
| 88 | two-sided carry v x(a) + u x(b) = -2: a on one class mod \|u\|, forward pattern A_(iota(v)), backward A_(iota(u)); tooth pairs give exactly the unit indices, cofactor pairs every index; every pair machine of session 85, 3.5 produced by the recursion is a two-sided carry | K, W | `turn_pair`, `cofactor_pair`, `cofactor_leg`, `carry_num`; 3.2, 3.3 |
| 88 | map form across the cut: the alignments about M_0 at cut c are one to one with the quadruples (v, u, a, b), v, u signed products of rows in (c, q], x(a), x(b) open at cut q, v x(a) + u x(b) = -2; inverse j = k_v + v a | K, W | `split_exists`, `split_unique`, `sign_fix`, `cofactor_leg`, `carry_num`, `openc_umul`, `no_both`; 3.4 |
| 88 | the inversion on unit indices is realised by the carry by u = t^-2: A_(1/t) = k_u + u A_t (mod P_c); with the multiplications it generates a group of order 2 phi(P_c) on the units; iota on the ladder moves the other rows' mirror teeth by -2 k_p iota(t p*) and fixes the ends | K, W | `carry_mod`, `openc_congr`, `carry_mirror`; 4.3(a), 4.3(b) |
| 88 | tooth 0 of r lies on the link line of (r, r') iff r' \| r* - 2; at every cut c < r: home aligned about 1/r* iff the turn-conjugate mirror (2 - r*) has two teeth at every row <= c iff no link line from a row <= c passes through tooth 0 of r; the twin statement equals: above every q a row r whose tooth 0 lies on no link line from below | K, W | `link_line`, `own_turn_lands`, `home_inverse`; 4.2, 4.3(c) |
| 88 | FALSE AS STATED: "home is aligned about M_t at cut c iff neither t nor 2t - 1 is on a row"; instance c = 5, t = 10 (s = 3), home pair (-1, -19) open, 5 \| 10; holds on the units | W | 4.3(a) |
| 89 | the arrow r -> r' (r' \| r* - 2): every row has one; 2 - r* is the product of the signed arrow rows with multiplicity; the turn sends k_r to k_(2 - r*), home carried by the arrow rows | K, W | `LineSK50Walk.arrow_exists`, `row_factor`, `row_mod6`, `arrow_signed`, `turn_multiplier`; 1.2 |
| 89 | every arrow goes down (r' <= r - 2 for r = 1 mod 6; r' <= (r + 2)/5 for r = 5 mod 6) except the arrow from a lower twin p to p + 2, which is then p's only arrow; off the twin members every arrow is strictly down | K | `arrow_down_one`, `arrow_down_five`, `arrow_up`, `not_twin_down`; 1.2 |
| 89 | the rows of a twin pair have exactly one arrow each, to each other | K | `twin_arrow_lower`, `twin_arrow_upper`; 1.2 |
| 89 | every walk reaches a twin member; every nonempty closed set of rows holds a twin pair; the minimal nonempty closed sets are exactly the twin pairs | K | `walk_ends`, `closed_has_twin`, `twin_pair_closed`, `twin_minimal`, `minimal_is_twin`; 1.2 |
| 89 | landing tooth of r -> r' is k_w, w = (2 - r*)/r'*, cofactor -w; the other arrows are the rows of w; \|k_r'\| < \|k_r\| except on twin arrows (k_r' = -k_r); one step = the turn, then the inverse carry by w on w's comb; only the choice of r' is outside the family | K, W | `landing_own`, `carry_comp`; 1.3 |
| 89 | T(r'): tooth m' is an arrow iff its turn partner is an own column of a row; the rows keeping it out sit at m' = a'' - h''/r'*; the arrow's other arrows are the rows on column m' of the leg line | K, W | `landing_own`, `partner_strike`, `partner_never`; 2.2 |
| 89 | step above S: the rows with every arrow in S correspond one to one to the multipliers u made of S's signed rows with \|2 - u\| prime (r* = 2 - u); -k_r = k_u sits at tooth k_(u/s*) of each row s of u | K, W | `arrows_of_multiplier`, `turn_multiplier`, `landing_own`; 2.3 |
| 89 | on r -> r' -> r'' the walk enters r''s replay at offset D(r, r') from k_r' and leaves at offset 0; D = 0 exactly on twin arrows | W | `landing_own`, `link_halves`; 3.2 |
| 89 | along a walk: home and the twin own columns (k_p, -k_p) are alignments no row below p blocks; every other step r -> r' is the block of r's tooth-0 alignment by the smaller row r', and every blocker of tooth 0 is an arrow | K, W | `prime_open`, `own_turn_zero`, `not_twin_down`, `MirrorLegs.home_open`; 3.4 |
| 89 | the twin statement equals: above every q a row with an upward arrow, equivalently minimal closed sets above every q; equal to session 88's 4.2 (the same witnesses) | W | 4.2 |
| 89 | ends(r) (twin pairs reached) is nonempty; for non-twin r it is the union over the arrows; lower members at most r; depends only on the rows of 2 - r*; r = q^2 - 2 reaches exactly what q reaches | W | `walk_ends`, `closed_has_twin`, `not_twin_down`; 4.3(a) |
| 89 | on home's carry orbit the turn is u -> 2 - u, fixed point home; the pair (k_u, k_(2-u)) is aligned at cut c iff no row <= c divides u(2 - u) | W | `turn_multiplier`; 4.3(c) |
| 90 | carry of a turn pair {u, 2 - u} by s = 1 - 6k_s: 2 - su = s(2 - u) + 12k_s, k_(su) = k_s + s k_u; a row of s never blocks 2 - su, a row r not on s blocks iff u = 2/s mod r; an arrow r of u stays an arrow of su iff r \| k_s; a common arrow of u and s is never an arrow of su | K | `LineSK51Up.carry_arrow`, `common_arrow_lost`, `partner_index`, `partner_never`; 1.2, 2.2 |
| 90 | along carries v = v0 + Mm the rows that never block 2 - uv are exactly the rows of u and the rows of M not dividing 2 - u v0; every other row blocks once per period r | K | `progression_rows` (from `linear_live`); 1.3 |
| 90 | turn of a product: (2 - u)(2 - u') = (2 - uu') + 72 k_u k_u'; kept arrows of u are those with r \| k_u' (session 87's ladder rule in another arrangement) | W | 2.2, 2.3 |
| 90 | square step: w = 3 - 2u is the multiplier at column -2k_u with 2 - w = 2u - 1; f = u w^2 at column 144k^3 - 3k, 2 - f = (2 - u)(2 - w)^2, 2(-f) = T(12k) - 2; every row of the image is a row of the pairs at columns k and -2k; never a twin pair for k != 0 | K | `square_step`, `T_sub_two`, `T_add_two`; 3.2 |
| 90 | level step on turn pairs: column n -> 36n^3 - 3n, u -> (1 + u)(2 - u)^2 - 1 = 1 - T(1 - u), 2 - g = (3 - u)u^2 - 1 = T(1 - u) + 1; the level image of column 2n is column 2m, m the square image of column n | K | `level_column`, `level_multiplier`; 3.3, 3.4 |
| 90 | a map naming a row of a smaller pair on every image never yields a twin pair (the image's rows are its own numbers, above every smaller pair's numbers); carry and product with \|s\|, \|u\| > 1 and the square step are such maps | W | 4.3(a) |
| 91 | step-one law: for u = p* c, c = 1 - 6t (the image on tooth t of p's comb, column k_p + p* t), a row r not on c is an arrow of p iff r \| 12t - (2 - u); at a twin base, for a row of N: L iff 12t = -1 (mod L), R iff 4t = 1 (mod R); for a row of N': L iff 4t' = 1, R iff 12t' = -1; column form L iff k_p = -n (mod L), R iff k_p = n (mod R) | K | `LineSK52Climb.step_one_arrow`, `step_one_N_left`, `step_one_N_right`, `step_one_N'_left`, `step_one_N'_right`, `step_coprime`; 1.2 |
| 91 | every row of a level-k image has p* = 1 mod 2 * 3^(k+1) and own column k_p = 0 mod 3^k | K, W | `level_own_column` (the class +-1 mod 3^(k+1) is session 76, W); 1.3 |
| 91 | the three roots of y^3 - 3y -+ 1 mod p form one orbit of y -> 2 - y^2 (resp. y^2 - 2); in offsets from k_p the left map is d -> -2d(1 + 3d) | W | 1.4 |
| 91 | order law: p \| T_k(X) - 1 iff u_X has order 2 * 3^(k+1) mod p, p \| T_k(X) + 1 iff order 3^(k+1); level 0 is the base; a row meets X's orbit at most once | W | session 76 steps 4, 5 per column; 3.2 |
| 91 | the climb statement C implies the twin statement | W | 3.1 |

FALSE AS STATED this session: (C1) "level 1 of every twin pair climbs", instance column 23; (C2) "some level <= 2 of
every twin pair climbs", instance column 87. Counterpoints and adjudications in 3.4.

## 7. Where line S stands

PROVED in the kernel this session: `LineSK52Climb` (8 theorems). The kernel holds 649 theorems in 55 files.
- The climb from a twin base goes up by the level step and down by the walk.
- Up: a row p meets the orbit of X exactly at the level fixed by the order of u_X mod p (3^j or 2 * 3^j, level j - 1).
  Its own column lies on a multiple of 3^(j-1).
- First step down: a base row is an arrow of an image row p exactly at the tooth t = -1/12 (mod L) or 1/4 (mod R)
  of p's comb that carries the image column.
- The walk ends above L exactly when it meets a twin member above L. At column 2 that happens at level 1, at
  column 23 at level 2 (twice). At column 87 it happens at no level <= 2, and level 3 found no climb within the
  stated bounds.
- The statement left, OPEN: C in order form. For every twin base X, some row p at which u_X has order 3^j or 2 * 3^j
  (j >= 2) has a walk ending on a twin pair above L. It implies the twin statement.
- OPEN on the tree, not worked here: the matched comparison of session 86, (Z1), (Z2), FW(q).

## 8. Next test (proposal)

The length-0 climb as a map from twin pairs to base classes. For a twin member P, the bases X it serves at length 0
are the X = u + 1/u (mod P) with u of order 3^j or 2 * 3^j (j >= 2). These are the T-preimage towers of the roots of
y^3 - 3y -+ 1 mod P: a set of classes closed under one step of T, of size fixed by the 3-part of P -+ 1.
- Build, argument first, the rule that places these classes on the leg line as offsets from P's own column, for one
  twin pair (P, P + 2) first. The two members have their 3-parts on different sides (P - 1, P + 1, P + 3).
- Then ask what the served classes of the twin pairs above L leave uncovered at a base column n.
That is the length-0 core of C, put as a statement about classes, with no window.

## 9. Prior art

- Session 76's sources: Dickson polynomials, the cyclic cubic of conductor 9 and its Galois group (1.4, 3.2).
- Euclid's induction shape (C implies the twin statement).

