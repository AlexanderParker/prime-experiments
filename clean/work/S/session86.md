# Session 86. Line S: the carry above the cut

Date: 2026-12-05. One session in four parts, approved by the owner. The node is a child of the session 85 node (the
sign of a column) on line S.

## The manager's check of session 85, and the two corrections

The numbers show 0 differences. LineSK46Sign was rebuilt alone: 8 theorems, with `pow_le_prod` on propext only.

**Correction 1 (Part 4 baseline): CONFIRMED.**
- In the shift baseline, a shift k with p | 3k + 1 makes row p divide both members of the shifted pair or neither.
  Keeping only coprime pairs leaves, over the shifts, a share (p - 1)/(p + 1) struck by neither member, against
  1 - 2/p on the real machine. So "shift-coprime" did not carry the real strike rule.
- The row-exact baseline takes the shifts k <= 100 with 3k + 1 free of the rows 5..53. There are 39 such shifts, and on
  them every row strikes one member and never both. Re-checked (`work/S/session86.py`, seconds), with the pairs taken
  over the whole prefix of n: 22,581 pairs; per 579 columns, (1,1) 87.4, mixed 215.9, (2,2) 110.7; mean sign -0.0083.
  The manager's 20,308 pairs keep n + k inside the prefix and give (1,1) 89.2, mean -0.0061. Both lead to the same
  reading.
- The local twin factor over the rows 5..53 is prod (1 - 2/p)/(1 - 1/p)^2 = 0.8834, against 89.2/101.5 = 0.879.

**Adjudication of session 85 Part 4, recorded in this form:**
- For the sign sum: the strike rule gives -0.006 to -0.008 against -0.088 real. "F3's sign bias = the strike rule" is
  FALSE AS STATED at the q = 53 prefix; the sign deficit is MEASURED at 2.0 spreads.
- For the twin count: the strike rule gives the deficit. The real count is 92; row-exact gives 87.4 to 89.2;
  independent legs give 101.5; the factor is 0.88, the local twin factor (Hardy-Littlewood). PROVED as the per-row
  law (1 - 2/p against (1 - 1/p)^2), MEASURED on the prefix.

**Correction 2 (session 85, 3.5(c)2): CONFIRMED.**
- "The carry does not act on U" holds only for the rows up to the cut: p(6n - 1) is closed at c when 5 <= p <= c
  (`open_fail`).
- For a row p above the cut, the carry keeps the column open at c (`openc_carry`, Part 1).
- The record of session 85 is corrected here; its file is left as written.

**The margin.** mean_U sigma - (2 S2/|U| - 1) = (sum_U sigma - 2 S2 + |U|)/|U| = 2T/|U| exactly (identity of 85, 2.3).
At q = 1009 it is 2 . 8,278/19,631 = 0.8434.

# Part 1. The carry above the cut

## 1.1 Pre-registration

- G4, open iff open, and the sign are decided by `liou_mul` and prime divisibility (kernel now).
- The bijection is decided by those and by the 6-class arithmetic.
- The pairing of legs is decided by p mod 6.
- The open count over a full period is decided by CRT. On pI it is not decided exactly: it is measured (G2).

## 1.2 G4 for every cut (PROVED; `Fc_mul`, `openc_mul`)

F_c(N) = lambda(N) if no row 5..c divides N, and 0 otherwise. A prime divides ab iff it divides a or b, so
open_c(ab) iff open_c(a) and open_c(b). With `liou_mul`, F_c(ab) = F_c(a) F_c(b) for all nonzero a, b (not only
members of the line). Its values at primes: 0 at the rows 5..c, -1 at every other prime. On the line (coprime to 6),
F_c is completely multiplicative.

## 1.3 The carry above the cut (PROVED; `openc_carry`, `Fc_flip`, `Fc_carry`)

For every cut c, every row p > c and every set I of columns, n -> a = p(6n - 1) maps U_c(I) one to one onto the comb
of p in the open set at c of the gap-2p machine on pI, with the sign kept.
- **The comb.** p | a iff p | a + 2p (`one_tooth`). For a = -p mod 6 with p | a: a = pA with A = -1 mod 6, so
  A = 6n - 1 and a + 2p = p(6n + 1). So the comb pairs are exactly the images of the columns. The range a in pI iff
  n in I.
- **Open iff open.** A row r <= c divides pA iff it divides A, since r != p (`openc_carry`).
- **Sign.** F_c(pA) F_c(p(A + 2)) = F_c(A) F_c(A + 2) (`Fc_carry`).
- **Kinds.** Omega(pA) = Omega(A) + 1 for each member, so (i, j) goes to (i + 1, j + 1). Gate G1 re-checked at q = 101:
  all 17 rows p = 23..97 give comb = U and sign sum +82, with 0 mismatches.
- **Where a row p <= c fails.** p(6n - 1) is closed at c (`open_fail`). The comb of p in the open set at c of the
  gap-2p machine is empty, and the carry lands in the zeros of F_c.

## 1.4 Row p inside its gap-2p machine (PROVED; `one_tooth`, `two_teeth`)

- Row p has one tooth: it divides both members or neither.
- Every other row r >= 5 has two teeth, a = 0 and a = -2p mod r, which are distinct because r does not divide 2p.
- **Pairing of the legs.**
  - p = 1 mod 6: a = 6n - 1 is on the left leg, and a + 2p = 6(n + (p - 1)/3) + 1. The gap-2p machine pairs the left
    member of column n with the right member of column n + (p - 1)/3.
  - p = 5 mod 6: a = 6n + 1, and a + 2p = 6(n + (p + 1)/3) - 1. It pairs the right member of n with the left member of
    n + (p + 1)/3.
  - (The comb pairs are the carried columns; see session 85, 3.2.)
- **Open counts over a full period** (CRT, PROVED). Take a range of a that is a full period of the rows 5..c and of p.
  The open density per pair is prod_{5 <= r <= c} (1 - 2/r) for both machines, because every row <= c keeps two teeth.
  The comb condition a = 0 mod p is independent of them. So the open count of the gap-2p machine is exactly p times
  its comb's, which is p times the mean |U_c| of the carried range. Off the comb, the count is exactly (p - 1) times.
- **On pI**, which is not a full period, the ratio is MEASURED. G2 gives total/|U| = 46.8, 100.6, 198.3, 311.9 at
  p = 47, 101, 199, 313 (q = 317), and off/on = p - 1 to three digits at q = 101.

# Part 2. The exact comb law

## 2.1 Pre-registration

- The one-member law (the share of each Omega among the c-rough numbers near x) is decided by the Buchstab recursion
  (prior art).
- The shares within U, where both members are open, are two-member laws and are not decided.

## 2.2 Comb and off-comb from one-member laws

- **One-member law (prior art: Buchstab 1937, de Bruijn).** Among c-rough numbers near x, with u = ln x / ln c, the
  share with Omega = k tends to a function of u. For 1 < u < 2 all are primes. For 2 < u < 3 the prime share is
  1/(1 + ln(u - 1)) and the rest have Omega = 2. So the one-member mean of lambda is m(u) = -1 on (1, 2) and
  (ln(u - 1) - 1)/(1 + ln(u - 1)) on (2, 3), which equals -0.181 at u = 3. Beyond u = 3, m(u) is given by the same
  recursion with Omega up to floor(u), and it tends to 0.
- **Comb** (PROVED: 1.3). The members are pA, p(A + 2), where A runs over the open left members of U at size
  x/p (u_A <= 3 in the window). Each comb member's one-member mean is -m_U(u_A), where m_U is the mean of lambda over
  the members of U, a two-member set. The comb sign equals sigma on U.
- **Off the comb.** The members are c-rough numbers near x not divisible by p, with u from about 1.5 + ln p/ln c to
  3 + ln p/ln c (up to 4.5 at p ~ q), and Omega up to 4. Their one-member means are close to m(u) at those sizes:
  G3 gives -0.128 at q = 101, p = 23, down to -0.03 at q = 317, p = 313.
- **Same-size independence**, the prediction from one-member laws alone:
  - Comb: the size average of m_U,L m_U,R, an order-1 positive quantity, about (2 pi - 1)^2 with pi = 0.6 to 0.7.
    The binned values at q = 101 and 1009 are +80.7 and +2,006, against real +82 and +1,923.
  - Off the comb: the size average of m(u) m(u') at sizes 2p apart, small. G3 gives +0.0162 against +0.0083 at
    q = 101, p = 23, and +0.0060 against +0.0119 at q = 317, p = 47.
  - Gates re-checked: q = 101, p = 23 gives 8,670 columns, +72, +0.0083, and one-member means -0.1278, -0.1271
    (product +0.0162).

## 2.3 What is forced, and what is not

- **Forced by size and kinds (PROVED).**
  - The comb's members are one gear (p) plus an open member of the window, so u_A <= 3 and Omega in {2, 3}.
  - The off-comb members have no forced gear and lie at sizes up to p times larger, where m(u) is near 0.
  - The difference between +0.2081 (comb) and +0.0083 (off) at q = 101, p = 23 is the difference of the one-member
    laws: m_U at size x/p is order 1, m at size x is small.
- **Not decided by one-member laws.** The link between the two legs, that is the mean sign minus the size average of
  the product of one-member means.
  - On the comb, that link is the U statement of session 85 (OPEN). Even the one-member shares within U (m_U,L, m_U,R)
    are two-member quantities: the share of primes among left members whose right member is open is a twin-type count.
  - Off the comb, G3's means sit within 0.4 to 2.0 spreads (1/sqrt(columns)) of the product of the one-member means
    at all seven rows. MEASURED.
  - The laws in hand give no bound on the off-comb link at a power cut. For a fixed cut, see Part 4, 3(a).

# Part 3. The sum over rows p

## 3.1 Pre-registration

- The identity is decided by the bijection of 1.3.
- The difference of the two weights is decided by orthogonality mod p.
- The three-number sum is prior art (seeding context only). Its exact citation for the window's ranges is not located.

## 3.2 The identity (PROVED; 1.3)

For a set P of rows above the cut and a range Y of a (on the class a = -p mod 6 for each p):

    sum_{p in P} sum_{n in U_c(Y/p)} sigma(n) = sum_{p in P} sum_{a in Y, p | a} F_c(a) F_c(a + 2p).

Without the condition p | a, the right side is the three-number sum sum_{p in P} sum_{a in Y} F_c(a) F_c(a + 2p) over
(a, p, a + 2p).

## 3.3 Seeding context: the three-number sum (not re-derived)

In the machine's words, the expected shape is a circle-method count:

    sum_p sum_a F_c(a) F_c(a + 2p) = integral of |S_F(alpha)|^2 S_P(-2 alpha) d alpha,

with S_F the exponential sum of F_c over Y and S_P the sum over the primes in P.
- **Minor arcs:** Vinogradov's bound for S_P (1937).
- **Major arcs, when P is comparable to Y:** Davenport's uniform bound for lambda (1937), carried to F_c for a fixed
  cut through F_c = lambda . 1_rough and the divisor expansion over the rows up to c.
- **Major arcs, when P = Y^theta (the window has P <= q = Y^(1/3)):** F_c on almost all short intervals of length
  Y^theta, twisted by characters mod small r (Matomaki-Radziwill 2016, for bounded multiplicative functions). At the
  power cut c = q^(2/3), F_c is supported on a set of density about 1/ln c, so the saving needed is beyond that
  density.
- **Expected outcome:** the main term from the major arc at 0, which is pi(P) . |Y| . (the local factor of the rows
  <= c) . (the product of the one-member means at the sizes). This agrees with G3. The theorem covering exactly these
  ranges (P = Y^(1/3), power cut) was not located. OPEN as a citation.

## 3.4 The difference, exact (PROVED; orthogonality)

    p . [p | a] = 1 + sum_{j = 1}^{p-1} e(ja/p).

So

    sum_{p in P} p . (comb sum at p) = sum_{p in P} (all-a sum at p) + sum_{p in P} sum_{j=1}^{p-1} sum_{a in Y} F_c(a) F_c(a + 2p) e(ja/p).

The difference is exactly the twisted correlations at the frequencies j/p.
- They are not small on the window: the comb (+0.2081) and the off-comb (+0.0083) differ in order 1 at q = 101,
  p = 23. The class 0 mod p carries a one-member shift (one more gear, size divided by p), so it is not a typical class.
- The comparison that can hold is the comb against the product of its own one-member means, not against the all-a sum.
- Comparing comb with all-a is FALSE AS STATED on the window. Instance: q = 101, p = 23, comb +0.2081 against
  all-a +0.0083 + (comb - off)/p, about +0.017.
  - Counterpoint: at a fixed cut, as the range grows, u -> infinity and m(u) -> 0, so both sides tend to 0 and the
    comparison holds in the limit.
  - Adjudication: refuted at the power cut (instance above), and it stands only where the one-member means vanish.

# Part 4. The statement left

## 4.1 Pre-registration

- Decided: equality with session 85's statement (1.3 makes every comb a copy of U).
- What each published step uses: written from the papers' structure (statements checked against abstracts only).
- G5: decided by the lemma of 85.
- (Z2) against the sign statement: one direction decided by session 84's (a).

## 4.2 The exact statement (PROVED: equal)

A twin column lies in I iff, for some (equivalently, every) row p in (c, q], the mean sign on the comb of p in the
gap-2p machine exceeds 2 S2/|U| - 1. The margin is 2T/|U|. Every comb is a bijective, sign-kept copy of U_c(I) (1.3).
So the statement is **equal** to the statement left in session 85, and to "I holds a twin column".

The comb law of Part 2 is "comb mean = product of its one-member means + link". The statement asks that the link
stays above 2S2/|U| - 1 - (size average of m_U,L m_U,R). That is about -0.73 - 0.1 per column, against an observed
link within 0.004 of 0 at q = 1009. OPEN.

## 4.3 What each published step uses, and what the machine supplies

The steps of Tao 2016 and their exact quantities:
- **(i) Dilation.** E^log_n G(n) G(n + h) = E^log_n G(pn) G(pn + ph), up to O(1/log w) per p.
  - It uses the invariance of the log measure under n -> pn, on the whole set of columns.
  - On U_c this is present for the rows above the cut: the carry maps U_c onto the comb, open set to open set (1.3).
    PROVED.
- **(ii) Entropy decrement.** It uses the mutual information between the block (G(m + j))_{j <= H} and
  (m mod p)_{p in a scale}, bounded by H log 3 for any three-valued G, summed over scales.
  - The bound itself holds for F_c.
  - Its reading, "the class 0 mod p is typical, so p . 1_{p|m} can be replaced by 1", fails on the window at the
    power cut (3.4): class 0 carries a one-member shift.
  - The needed form: class 0 typical **relative to its own one-member law**. OPEN.
- **(iii) Reduction to linear phases** on short intervals: E_p sum_m G(m) G(m + p) e(alpha m)-type bilinear sums.
  - The size of the set enters as the normalisation. On U the main term has size |U| ~ |I|/ln^2 c, so the errors must
    beat 1/ln^2 c.
- **(iv) Matomaki-Radziwill(-Tao):** small averages in almost all short intervals.
  - Their saving is a negative power of log h, relative to the full count.
  - On a support of density 1/ln c per member, the relative error must beat that density. This is not in the
    published statements for a cut that is a power of the range. OPEN.

What the machine supplies:
- **(a) The cut is free.** The identities of 1.3 and 3.2 hold at every cut (PROVED).
  - For a fixed machine 5..c, F_c is one fixed completely multiplicative function on the line. It differs from lambda
    only at the finitely many rows <= c, so its pretentious distance to every n^(it) chi(n) differs from lambda's by
    at most a bounded amount.
  - If the hypothesis of Tao's Elliott form is that distance -> infinity (the abstract states the extension to
    non-pretentious bounded multiplicative functions; the exact theorem was not read), it applies to F_c as stated.
    It then gives: the log-weighted sign sum on the open set of the fixed machine 5..c, over windows of ratio w -> infinity,
    is o(ln w) times the column count, so the mean sign on U_c -> 0 for each fixed c on log scale.
  - At those ranges the members exceed c^3, and the kinds lemma does not apply. So this says nothing on T.
  - Status: OPEN (statement check: the exact hypothesis of the Elliott form in arXiv 1509.05422).
- **(b) The margin is fixed.** The margin is 2T/|U| (PROVED, the identity). Its size at the window is MEASURED: 0.84
  at q = 1009. Its positivity is T > 0 itself, so "the margin is bounded below" is equal to the target and is OPEN.
  What is fixed is the tolerance: an estimate of mean_U sigma and of S2/|U| with a total error below 2T/|U| decides.
- **(c) Own candidates.**
  1. The comb is one fixed copy of U for every p in (c, q] (PROVED). So averaging over p adds no new columns, only new
     frames. The gain from p can come only from comparing the comb with the off-comb pairs of the same gap-2p machine,
     through 3.4's twisted sums.
  2. The class 0 mod p is atypical by a known amount: one more gear, size divided by p. The comparison that can hold
     is "comb link = off-comb link at matched one-member laws". OPEN; it is the next object.
  3. At phase zero, the rows in (c, q] cover U except the twin columns. A composite member of the window has a gear
     <= q, and a prime member exceeds q. So T = |U| - |struck by rows in (c, q]| (PROVED), and the sign statement is
     the statement that the real phases of the rows above the cut leave a column of U.

## 4.4 G5 and (Z2), written only

- **G5 (PROVED).** A prime member of the window exceeds q and takes no hit. A composite open member g g', with
  c < g <= g', has g < q. It takes 2 hits if g' <= q and g' != g, and 1 hit otherwise (g' > q, or g' = g, counting
  distinct rows). So H = (number of composite open members) + b = S1 + 2 S2 + b, with b the number of composite open
  members with two different gears both <= q. And S1 = (|U| - sum_U sigma)/2, from |U| - sum_U sigma = 2 S1.
- **(Z2) against the sign statement at this cut.**
  - (Z_theta) at theta = 2/3, which is (Z1) with (Z2), gives FW(q) (session 84, (a)). At phase zero FW gives an open
    column in [1, L2(q)], whose members lie below q^2 (6 L2(q) + 1 < q^2 at the machines checked). Such a column is a
    twin column, so the sign statement holds on that I. PROVED as an implication, given (Z_theta).
  - The converse: the sign statement is about one phasing (phase zero), while (Z2) bounds the excess at every
    phasing. No argument in hand passes from one phasing to all. OPEN.

# 5. The kernel: `LineSK47Carry`

`C:/dev/primes/proofs/LineSK47Carry.lean` (imports `LineSK46Sign`) has two definitions (`openc`, `Fc`) and 8 theorems:
- `openc_mul`, `Fc_mul`: G4;
- `openc_carry`, `Fc_flip`, `Fc_carry`: 1.3;
- `open_fail`: where a row <= c fails;
- `one_tooth`, `two_teeth`: 1.4.

Built alone with one thread: exit 0 and an empty log on the second build. The first build failed on an unknown
Mathlib name in `one_tooth`.

Audit (`LineSAxioms.lean` regenerated): 574 theorems in 50 files, 0 sorryAx, 0 errors. Of the new theorems, 6 use the
three axioms, and `open_fail` and `one_tooth` use propext only. Output: `work/S/session86_axioms.txt`.

Runs this session: `work/S/session86.py`, seconds. It covers the correction 1 baseline at q = 53, G1 at q = 101 (17
rows), G3 at q = 101, p = 23, and the margin at q = 1009. It imports `session85.py`, which re-prints its own checks.
Nothing larger was run.

## 6. The ledger of line S, sessions 50 to 86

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

FALSE AS STATED this session:
1. "The comb is a typical class: the comb sum equals the all-a sum divided by p." Instance: q = 101, p = 23, where the
   comb mean is +0.2081 and the all-a mean is about +0.017. After the counterpoint (at a fixed cut, both tend to 0), it
   is adjudicated as refuted at the power cut only.
2. Recorded from session 85 in corrected form:
   - "F3's sign bias = the strike rule" is refuted at the q = 53 prefix (row-exact baseline -0.006 to -0.008 against
     -0.088).
   - The twin-count deficit is the strike rule: factor 0.88, the local twin factor.

Session 85 corrections entered:
- shift-coprime does not carry the real strike rule (row-exact baseline adopted);
- 3.5(c)2 holds only for rows up to the cut.

## 7. Where line S stands

PROVED in the kernel this session: `LineSK47Carry` (8 theorems). The kernel holds 574 theorems in 50 files.
- Every row above the cut carries U_c one to one onto its comb in the gap-2p machine. So the statement left is one
  statement, equal for every p: mean sign on U > 2S2/|U| - 1, with margin 2T/|U| (0.84 at q = 1009).
- Off the comb, the gap-2p machine is the three-number object, and its expected law is the product of the one-member
  means.
- The comb differs from it by twisted correlations at j/p, which carry the one-member shift of class 0.
- OPEN:
  - the comb link against the off-comb link at matched one-member laws;
  - the exact Elliott hypothesis for F_c at a fixed cut;
  - (Z1), (Z2), FW(q).

## 8. Next test (proposal)

Argument first: the matched comparison. In one gap-2p machine, compare the comb pairs p(A, A + 2) with off-comb pairs
whose members have the same one-member laws: one gear p' in (c, q] and a cofactor at size x/p'. Those are the combs of
the other rows p' carried into the same machine through the pairing of 1.4. Ask whether the twisted sums of 3.4,
restricted to matched classes, reduce to correlations whose sign the three-number method decides.

## 9. Prior art

- Buchstab 1937, de Bruijn (rough-number laws).
- Vinogradov 1937.
- Davenport 1937.
- Tao 2016 (log two-point Chowla and Elliott; arXiv 1509.05422).
- Matomaki-Radziwill 2016.
- Helfgott-Radziwill 2021 and Pilatte 2023 (quantitative two-point bounds; not used).
- Hardy-Littlewood (local twin factor).

