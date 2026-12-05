# Session 61, line S: the composition, the column chain in the kernel, the prefix slack of a class

Date: 2026-11-29.

## 0. The owner's check of session 60 and the owner's findings

Owner's check: 0 differences. The five files of session 60 rebuilt one at a time with one thread (LineSK14Link
31 s, LineSK15Classes 34 s, LineSK16Coeff 27 s, LineSK17RunE 26 s, LineSK18PairSum 26 s), 0 errors; LineSAxioms
309 `#print axioms` lines against 309 theorem declarations, 0 sorryAx, 295 on the three axioms, 6 on propext
and Quot.sound, 8 on propext; no sorry, admit, axiom, native_decide or extern. Recomputed by the first open
column of each start over the five classes of the row 5: N(q) = 780, 7,144, 33,090; F3 slack 0.543, 0.531,
0.559; twin slack 2.566, 3.023, 3.952; class part 2.022, 2.492, 3.394; the instance 5..19, the row 5 at the
phase 1, column 19: 256 starts reach it, mu = 0.7031, delta = 0.3904.

- (G1) At L = W the class statement is FW split by the phase of the row 5. With C0, P (1 - d)^W < 1, so the
  lemma at W is N(W) = 0, which is each of the five classes empty; and a class with a start left at W has
  D_f > 0 (its share is at least 5/P, above (1 - delta)^(C_f)). So "D_f(W) <= 0 for the five classes" is FW
  itself, stated per class. It adds content only through an argument across L from q to W; by
  `exists_class_above`, `row_five_base` and the session 57 instance, that argument must use L >= q.
- (G2) "SF summed against -(R + U) summed" is D_f <= 0 restated (D = R + U + SF). Not the next test.
- (G3) `F3_twin` and `row_five_base` are not composed: no single kernel theorem states the twin lemma at L
  from D_f <= 0 at the five classes of the row 5.

## 1. Pre-registration (written before any run of Part 2)

Object. A class f (a phase of the row 5, or a phase pair of the rows 5, 7), its fixed columns c_1 < c_2 < ..
in the window 1..W (the columns the low rows leave open), the free rows the rest of 5..q. The conditional
miss mu_i = P(c_i missed | c_1 .. c_(i-1) struck) over the phase tuples of the free rows, delta =
prod_free (1 - 2/p). The prefix slack

  s_f(i) = i ln(1 - delta) - ln P(c_1 .. c_i struck) = sum_(k <= i) inc_k,   inc_k = ln((1 - delta)/(1 - mu_k)).

s_f(i) >= 0 at every i is the measured D_f <= 0 (session 60: 0 exceptions). Machines 5..19, 5..23, 5..29;
classes y = 5 (5) and y = 7 (35); every fixed column with a start left before it. Data: the chains saved in
session 60 (`s60_class_<q>_<y>_<i>.json`: per column the tuples alive and the misses), gated again here
against the runs count N(L) of the period (sum over the classes of the covering = N(L), 0 differences).

(a) Where the slack is spent: the columns with mu_i < delta (inc_i < 0), the drop inc_i there.
Prediction (mine): the spending columns are those of session 60 (16, 20, 21 for y = 5; 13, 33, 52 for y = 7),
each drop below 0.35 in size, and s_f stays above 0.4 at every column after the first spending column.
Refuted by: a different count, a drop of 0.35 or more, a prefix slack below 0.4 after the first spending.

(b) Where it was built. For a spending column c_i and a free row p, the columns c_j (j < i) with
c_j = c_i mod p share the class of p with c_i (a phase of p striking c_j strikes c_i; striking c_j pins the
phase of p to the two phases on that class). The gain at c_j is max(inc_j, 0). Tests, at every spending column:
- T1 (union): the gains at the earlier columns sharing a class of some free row with c_i, each column once,
  sum to at least -inc_i.
- T2 (one row): some single row p has gains at its sharing columns summing to at least -inc_i.
- T3 (net, with reuse): the columns are taken in order; each gain is a budget; each drop draws on the budgets
  of its sharing columns, oldest first; an exception is a drop the remaining budgets do not cover.
- The links of a phase striking two classes (c_j = c_i + h or c_i - h mod p, h = 3^-1 mod p), reported beside
  T1 as T1h (sharing columns of both kinds).
Owner's prediction: every drop at c_i is covered by the gains at earlier columns that share a class with c_i,
row by row (T1 and T3 with 0 exceptions). Mine: T1 0 exceptions; T2 fails at one spending column at least;
T3 0 exceptions. Refuted by: an exception, reported with its class, its column, its mu chain and the gains
of its sharing columns. Child if T1 fails: the drop against the gains of the links h apart (T1h).

(c) The mechanism by L. For the window 1..L, the free rows split into p <= 3L + 1 (a phase can strike two
columns of the window; `sharp_example` is the instance at the bound) and p > 3L + 1 (each phase strikes at
most one column of the window, `twin_one_each_sharp`). With z_b = 1 - delta_b, delta_b the product over the
rows above 3L + 1, and X_s the open fixed columns left by the rows p <= 3L + 1:

  s_f(C) = [C ln(1 - delta) - ln E_s z_b^(X_s)] + [ln E_s z_b^(X_s) - ln c_f]  (the small-row part, the rest).

Prediction (mine): at L >= q every free row has p <= q <= L < 3L + 1, so the rest is empty and the small-row
part is the whole slack: an identity, 0 exceptions. Below L = (q - 2)/3 the rest is >= 0 at every cell (a row
above 3L + 1 covers one column at most, so the coverings by those rows are at most independent) and the
small-row part carries the larger share. Refuted by: a row above 3L + 1 at some L >= q (not possible by the
range), a rest below 0 at L < (q - 2)/3.

Scorecard (filled in section 3).

| prediction | by | result |
|---|---|---|
| (a) spending counts as session 60, drops below 0.35, slack above 0.4 after the first spending | mine | |
| (b) T1 and T3 with 0 exceptions (covered row by row) | owner | |
| (b) T1 0 exceptions | mine | |
| (b) T2 fails at one column at least | mine | |
| (b) T3 0 exceptions | mine | |
| (c) at L >= q the rest is empty | mine | |
| (c) at L < (q - 2)/3 the rest is >= 0, the small-row part larger | mine | |

## 2. Part 1: the kernel

Five new files in `C:/dev/primes/proofs`, each compiled alone with one thread, one lean process at a time;
oleans written by hand for the imports. Audit `LineSAxioms.lean` regenerated over the 25 files of line S: 353
`#print axioms` lines against 353 theorem declarations, 0 errors, 0 sorryAx; 338 on propext, Classical.choice,
Quot.sound, 7 on propext and Quot.sound, 8 on propext. Of the 44 new theorems, 43 use the three standard
axioms and one (`stc_add`) propext and Quot.sound. No sorry, admit, axiom, native_decide or extern
(`work/S/session61_axioms.txt`).

| file | imports | lines | theorems | compile alone | contents |
|---|---|---|---|---|---|
| LineSK19Compose | K15 | 225 | 12 | 27 s | the composition of G3; the per-class form of FW (G1) |
| LineSK20Chain | K19 | 370 | 14 | 28 s | the column chain of a class; R_i + U_i <= 0 |
| LineSK21Split | K17 | 64 | 3 | 24 s | the rows above 3L + 1 cover at most independently |
| LineSK22Even | K1 | 186 | 6 | 24 s | N(L) even |
| LineSK23DeltaRho | K15 | 157 | 9 | 26 s | the closed form of Delta_2; the step of rho |

### Item 1: the composition (G3) and the per-class form of FW (G1)

PROVED (kernel), `LineSK19Compose`. The machine `5 :: high` in two teeth, the window 0..L - 1,
delta = dTw high, d = dTw (5 :: high) = (3/5) delta (`dTw_five`).
- `Nwin_row5`: N(L)/P = (1/5) sum over a < 5 of c_high(the fixed columns of the class a). Hypotheses: the rows
  prime and distinct (the period link needs them coprime).
- `twin_from_row5`: D_f <= 0 at the five classes (c_high(fixed columns) <= (1 - delta)^(C_a)) gives
  N(L) <= P (1 - d)^L, at every L. No hypothesis on L. This is `class_average` with `row_five_base` at
  z = 1 - delta >= 0 (`dTw_le_one`: the rows p >= 2 give delta <= 1).
- `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`: under P (1 - d)^L < 1, the lemma at L is N(L) = 0, which
  is every class empty, which is D_f <= 0 at every class. Both directions of G1.
- `class_left_above`: under P (1 - d)^L < 1 a class with a start left has D_f > 0. Two steps in the kernel:
  `c_ge_inv` (a positive covering is a count of starts over the period of the free rows, so at least
  1/prod high = 5/P) and `class_pow_le` ((1 - delta)^(C_a) <= 5 (1 - d)^L: one class is at most five times the
  mean of the five, and the mean obeys GF by `row_five_base`); then 5 (1 - d)^L < 5/P.
- `FW_classes_C0`: the three statements at L = W with P (1 - d)^W < 1 from `C0_conditional`. Hypotheses: the
  two bounds of Rosser and Schoenfeld as `C0_conditional` uses them, q >= 101, 0 < d < 1.

The hypotheses the kernel needed, as findings: a class with a start left exceeds its bound by the period count
of the free rows and the GF of the row 5 alone (no property of the free rows beyond coprimality); the
equivalence at W needs nothing beyond P (1 - d)^W < 1.

### Item 2: the column chain and R_i + U_i <= 0

PROVED (kernel), `LineSK20Chain.muU_twin`: R_i + U_i <= 0, that is mu^U_i >= delta, at every column of every
class, on every machine.

Written proof (the kernel follows it). The free rows, the earlier fixed columns E = {c_1, .., c_(i-1)}, the
tuples alive (every column of E struck). T_p = the phases of the row p on a column of E (m_p = |T_p|). The
chain miss of the row p at c_i: 1 on T_p when the class of c_i is new (the row is used up), the raised share
max(0, 1 - 2/(p - m_p)) off T_p when the class is new, 1 - 2/p when the class is old. mu^U_i is the mean of the
product of the chain misses over the tuples alive.
1. Over all p phases of the row, the mean chain miss is at least 1 - 2/p: m_p * 1 + (p - m_p)(1 - 2/(p - m_p))
   = p - 2 when p - m_p >= 2, and m_p >= p - 2 otherwise (`Elev_chain_ge`). So the mean of the product over all
   tuples is at least delta (the rows are independent there).
2. Moving one row from a phase off T_p to a phase on T_p does not lower its chain miss (1 is at least the
   raised share; equal when old), and does not lower the indicator of alive: a phase off T_p strikes no column
   of E (`monP_cover`).
3. The Harris step, one row at a time (`harris`): for a product g of level functions (t on T, b <= t off T,
   b >= 0) and a G that does not decrease when a row moves onto its T, E[g G] >= E[g] E[G]. Induction on the
   rows below, then Chebyshev's sum inequality on the row (`MonovaryOn.sum_mul_sum_le_card_mul_sum`).
4. So E[prod chain misses * 1_alive] >= delta * P(alive), and mu^U_i >= delta (`chain_ge`, `muU_ge`).

Mechanism: the used-up rows are the rows the alive tuples favour (they struck an earlier column), and their
chain miss is 1; the raised share of the other rows is exactly the miss that keeps the mean of a row at
1 - 2/p. Conditioning on alive moves weight onto the used-up rows, so the conditional miss can only rise.

The hypotheses the kernel needed, as findings: rows with p >= 2 phases and k = 2 <= p; no primality; any class;
any column; any marking of which rows are old (the bound holds for every choice of the old rows, so the shared
classes play no part in R + U <= 0). Equality at i = 1 (E empty). Prior art: the Harris inequality (1960),
here with a two-level order on each row.

### Item 3

- N(L) even: PROVED (kernel), `LineSK22Even.Nwin_twin_even`, every L >= 1, rows p >= 5 (no primality, no
  coprimality). The mirror n -> -n and the period P give the involution s -> (1 - L - s) mod P of the struck
  starts; a fixed start has 2s + L - 1 = P q, its window holds the column y with 2y = 2s + L - 1 (L odd) or
  2y + 1 = 2s + L - 1 (L even), and a row on 6y - 1 or 6y + 1 would divide 1, 2 or 4. `even_card_of_invol`: a
  finite set closed under an involution with no fixed point has even size. `Nwin_le_one`: N(L) <= 1 gives
  N(L) = 0.
- The closed form of Delta_2: PROVED (kernel), `LineSK23DeltaRho.delta_two` (every z): (1 - d_2 + d_2 z) g_2(L)
  - g_2(L + 1) = (1 - z)^2/4 z^((L-1)/2) for L odd, 0 for L even (`X2_eq`: X = floor((L + f mod 2)/2) at the
  phase f); `delta_two_tilt`: at z_2 = 1 - 2 d_q it is d_q^2 z_2^((L-1)/2).
- The step of rho: PROVED (kernel), `Phi_step` (Phi(L, r :: ps) + Phi(floor(L/r), ps) = Phi(L, ps); r prime,
  the rows of ps primes other than r) and `rho_step` (rho(L, r :: ps) = rho(L, ps)(1 - beta_r/r)/(1 - 1/r),
  beta_r = r Phi(L/r, ps)/Phi(L, ps); L > 0, Phi(L, ps) != 0).
- C1 in two teeth: not reached this session. OPEN: M1 in two teeth on L <= q (the lift of C1 of session 52, its
  first rung, at the combs of two or more rows).

### The rest of the split (from Part 2 (c))

PROVED (kernel), `LineSK21Split.rest_nonneg`: on L + 1 columns, the big rows prime with p >= 5 and
p >= 3L + 2, c_(small ++ big)(O) <= E_small (1 - delta_b)^(X_small). From `twin_one_each_sharp` (a big phase
strikes at most one column of the window) and `K_right` (rows with one strike each cover at most
independently), on every tuple of the small rows.

## 3. Part 2: the prefix slack of a class along its columns

Gate: on every (machine, y) the sum over the classes of the alive starts after the fixed columns <= L equals the
runs count N(L) at every L = 1..W: 0 differences (N(q) = 780, 7,144, 33,090). s_f(1) = 0 at every class
(mu_1 = delta exactly). Script `work/S/session61.py` (parts GATE, SLACK, SPLIT); results
`work/S/s61_slack_<q>_<y>.json`.

### (a) Where the slack is spent

| machine, y | spending columns | i range | largest drop (class, i, column) | least s_f after the first spending (class, i, column) |
|---|---|---|---|---|
| 5..19, 5 | 16 | 5..13 | 0.4486 (phase 0, 10, 17) | 0.1244 (phase 2, 6, 10) |
| 5..19, 7 | 13 | 3..7 | 0.1320 ((0, 5), 5, 13) | 0.5556 ((0, 3), 5, 15) |
| 5..23, 5 | 20 | 5..16 | 0.3190 (phase 0, 10, 17) | 0.1031 (phase 2, 6, 10) |
| 5..23, 7 | 33 | 3..13 | 0.6912 ((2, 4), 12, 28) | 0.3295 ((0, 3), 5, 15) |
| 5..29, 5 | 21 | 5..25 | 0.4033 (phase 0, 25, 42) | 0.0892 (phase 2, 6, 10) |
| 5..29, 7 | 52 | 4..18 | 0.6248 ((0, 0), 17, 38) | 0.2751 ((0, 3), 5, 15) |

The classes of the row 5 (the column, the drop there, the prefix slack after it; the phase 1 is the phase 0
shifted by one column, the phase 4 the phase 3):

| machine | phase 0 | phase 2 | phase 3 |
|---|---|---|---|
| 5..19 | c12 -0.131 (0.645), c17 -0.449 (1.000), c22 -0.307 (2.109) | c8 -0.082 (0.259), c10 -0.135 (0.124), c15 -0.376 (0.489), c20 -0.306 (1.710) | c9 -0.161 (0.259), c14 -0.191 (0.864), c19 -0.336 (2.016) |
| 5..23 | c12 -0.071 (0.512), c17 -0.319 (0.751), c22 -0.169 (1.551), c27 -0.019 (3.183) | c8 -0.051 (0.206), c10 -0.103 (0.103), c15 -0.277 (0.386), c20 -0.245 (1.028) | c9 -0.111 (0.206), c14 -0.111 (0.663), c19 -0.254 (1.273), c24 -0.136 (2.525) |
| 5..29 | c12 -0.056 (0.419), c17 -0.233 (0.627), c22 -0.098 (1.267), c42 -0.403 (9.107) | c8 -0.035 (0.172), c10 -0.083 (0.089), c15 -0.208 (0.338), c20 -0.172 (0.840), c40 -0.403 (8.818) | c9 -0.084 (0.172), c14 -0.078 (0.547), c19 -0.168 (1.012), c24 -0.105 (1.904) |

Mechanism. The spending columns of a class of the row 5 come 5 columns apart (12, 17, 22; 8, 10, 15, 20; 9,
14, 19, 24): the class repeats with the period of the row 5, and the row 7 has h = 3^-1 = 5 mod 7, so a phase
of the row 7 on the column c - 5 also strikes c (the other distance, 7 - h = 2, links 8 and 10). Once c - 5 is
struck, the phases of the row 7 that struck it carry a strike to c: the conditional miss at c falls below
delta. The least prefix slack after the first spending sits at the phase 2, column 10 (i = 6) on all three
machines: 0.1244, 0.1031, 0.0892, that is 0.814, 0.810, 0.808 times delta^2 (delta^2 = 0.1524, 0.1271, 0.1102).
The prefix slack at a fixed early column scales with delta^2.

### (b) Where it was built

| machine, y | spending columns | T1 (shared class) exceptions | T2 (one row) | T3 (net) | T1h (class or phase) |
|---|---|---|---|---|---|
| 5..19, 5 | 16 | 9 | 9 | 9 | 0 |
| 5..19, 7 | 13 | 11 | 11 | 11 | 5 |
| 5..23, 5 | 20 | 7 | 7 | 7 | 0 |
| 5..23, 7 | 33 | 11 | 11 | 11 | 5 |
| 5..29, 5 | 21 | 7 | 7 | 7 | 0 |
| 5..29, 7 | 52 | 8 | 13 | 10 | 0 |

- "Every drop at c_i is covered by the gains at earlier columns that share a class (a residue) of some free row
  with c_i" (T1): FALSE AS STATED. Instance: 5..19, the row 5 at the phase 0, i = 10, column 17; mu chain
  R 0.3773, U 0.6884, SFc 0.0544, mu 0.0453 (delta 0.3904); drop -0.4486; the columns sharing a class are
  i = 2, 6 (the row 7), gains 0.1584. 53 exceptions in all.
- T2 (a single row) and T3 (net, each budget used once): FALSE AS STATED, the same instance (T3 short by
  0.2902). On 5..29, y = 7, T2 fails at 13 and T3 at 10 against 8 for T1.
- T1h, the gains of the earlier columns sharing a class or a phase with c_i (c_j = c_i, c_i + h or c_i - h mod p):
  0 exceptions on the 57 spending columns of the row 5 classes (y = 5) and on 5..29, y = 7. FALSE AS STATED on
  5..19 and 5..23, y = 7: instance 5..19, the rows 5, 7 at the phases (0, 4), i = 3, column 7, earlier fixed
  columns 3, 5; drop -0.0379 (5..23: -0.0041); the only links are to the column 3 (i = 1) through the rows 11
  (h = 4) and 13 (13 - h = 4), and the gain at i = 1 is 0 (mu_1 = delta). The five exceptions on each machine
  are this pattern shifted (columns x, x + 2, x + 4, the link from x to x + 4). The prefix slack there is held by
  the gain at the column 5, which shares nothing with the column 7.

Mechanism: in two teeth a drop is made by a phase striking two classes (a row with c_j and c_i a distance h
apart), not by the shared residue; the shared residue forces a strike (SFc), and the gains that pay for a drop
sit at the columns linked to c_i through the other class of a phase. Row by row on the classes of the row 5:
the links of the row 7 alone (its shared class or its phase) cover 15 of 16, 19 of 20, 20 of 21 drops; the
largest single-row cover is the row 7 at 8, 12, 13 drops, the row 11 at 5 and the row 13 at 3 on each machine.

### (c) The mechanism by L

- At L >= q every free row has p <= q <= L < 3L + 1: the rest is empty and the small-row part is the whole
  slack. An identity of the range: 0 exceptions, nothing to measure.
- At L < (q - 1)/3 (L <= 5, 7, 9): the split measured on every class, gated (c_f rebuilt from the law of X_s
  and the exact covering by the rows above 3L + 1, sum over a of (-1)^a C(k, a) prod (1 - 2a/p), against the
  chain: largest relative error 2.7 * 10^-14).

| machine, y | cells | rest < 0 | rest (least, largest) | cells with the small part the larger | least small part |
|---|---|---|---|---|---|
| 5..19, 5 | 23 | 0 | 0.0110, 0.0492 | 10 of 15 | -0.0480 (phase 2, L = 3) |
| 5..19, 7 | 141 | 0 | 0.0486, 0.2438 | 49 of 69 | 0.0000 ((1, 1), L = 2) |
| 5..23, 5 | 33 | 0 | 0.0098, 0.0521 | 20 of 25 | -0.0362 (phase 2, L = 3) |
| 5..23, 7 | 211 | 0 | 0.0090, 0.1894 | 117 of 137 | 0.0000 ((1, 1), L = 2) |
| 5..29, 5 | 43 | 0 | 0.0092, 0.0597 | 30 of 35 | -0.0292 (phase 2, L = 3) |
| 5..29, 7 | 281 | 0 | 0.0040, 0.2067 | 187 of 207 | -0.0003 ((2, 2), L = 5) |

(The share column counts the cells with a positive total s_f(C).) The rest >= 0 at every cell is PROVED
(`rest_nonneg`). The small-row part is negative at the phase 2, L = 3 (the fixed columns 1, 3), and there the
rows above 3L + 1 carry the slack.

### Scorecard

| prediction | by | result |
|---|---|---|
| (a) spending counts as session 60, drops below 0.35, slack above 0.4 after the first spending | mine | counts held (16, 13, 20, 33, 21, 52); drops refuted (0.4486, 0.6912, 0.6248); slack refuted (0.1244, 0.1031, 0.0892) |
| (b) T1 and T3 with 0 exceptions (covered row by row) | owner | refuted (T1 53, T3 55 exceptions) |
| (b) T1 0 exceptions | mine | refuted |
| (b) T2 fails at one column at least | mine | held |
| (b) T3 0 exceptions | mine | refuted |
| (c) at L >= q the rest is empty | mine | held (an identity of the range) |
| (c) at L < (q - 1)/3 the rest is >= 0, the small-row part larger | mine | rest >= 0 held and PROVED; small part larger at 413 of 488 cells, refuted at the other 75 |

## 4. The ledger of line S, sessions 50 to 61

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

Written only after this session: the size form of M, the class machine, the mirror-centre columns (session
50); the forms of the hazard (51); the shortfall closed form, C1 in two teeth (52); B4 of session 55 (the cut
share); theorem B (56, 57). N(L) even, the closed form of Delta_2 and the step of rho left the written list this
session.

## 5. Where line S stands

PROVED in the kernel, added this session: the twin lemma at L from D_f <= 0 at the five classes of the row 5
(`twin_from_row5`); below one start, the lemma, N(L) = 0, every class empty and D_f <= 0 at every class are one
statement, and a class with a start left has D_f > 0 (`FW_iff_classes`, `class_left_above`, `FW_classes_C0`);
R_i + U_i <= 0 at every column of every class on every machine (`muU_twin`, by the Harris step row by row);
the rows above 3L + 1 cover at most independently (`rest_nonneg`); N(L) even; the closed form of Delta_2; the
step of rho. 353 theorems in 25 files, axioms propext, Classical.choice, Quot.sound or fewer.

With D_f = (R + U) + SF summed over the columns and R + U <= 0 now a theorem at every column, what is left of
D_f <= 0 is the shared part SF = SFc + SFp. By G1 and G2 that is FW itself at L = W, and its content is an
argument across L from q to W. MEASURED on the classes of the row 5 (5..19 to 5..29): the prefix slack is
spent at columns 5 apart along the class, where the row 7 (h = 5) links c - 5 to c; every drop is covered by
the gains of the earlier columns sharing a class or a phase with it (T1h, 57 spending columns, 0 exceptions;
the links of the row 7 alone cover 54 of the 57); the shared residue alone does not cover (T1, FALSE AS
STATED). The least prefix slack after the
first spending is 0.81 delta^2 at the phase 2, column 10 on the three machines.

The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently D_f(W) <= 0 for the five classes of the
row 5, equivalently every class of the row 5 empty at W. OPEN.

## 6. Next test

Pre-register on the five classes of the row 5, 5..19 to 5..29, every L from q to W: T3h, the net form of T1h
(each gain at a column paid out once, to the drops linked to it by a shared class or a phase of a free row),
row by row: which row carries each link (the row 7 alone covers 54 of the 57 drops measured here; name the
rows of the other 3), and whether the paid
gain at c_j is the pair term P(c_j and c_j + h struck) - (1 - delta)^2 of the row 7 phases. If T3h holds, the
next kernel object is the pair bookkeeping: a drop at c bounded by the gain at c - h of the same row. Kernel
alongside: C1 in two teeth (M1 on L <= q at the combs of two or more rows).
