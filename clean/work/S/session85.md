# Session 85. Line S: the sign of a column on the real machine

Date: 2026-12-05. One session in four parts, approved by the owner. The node sits on line S, as a child of the open set
U_c at a cut (sessions 82-84): its objects are the columns, the rows up to a cut, and U_c.

## The manager's check of session 84

0 differences. LineSK45Cut was rebuilt alone: 4 theorems, all on the three axioms.
- delta' = E - (1 - s')|U'| holds exactly at all 5,425 phasings of q = 31.
- The m = 18l rows: 11,417, with 0 exceptions.
- The m/54 bound is reached at t = 66 and t = 234.

## Definitions

- Member sign: lambda(N) = (-1)^Omega(N).
- Column sign: sigma(n) = lambda(6n - 1) lambda(6n + 1).
- U_c(I): the columns of I that no row 5..c strikes.
- Visible part of a member at cut c: (-1)^(Omega of its c-smooth part). Rough part: the rest.
- Kernel: `liou N = (-1)^(length of N.primeFactorsList)`.

# Part 1. One row first

## 1.1 Pre-registration

- Expected: the flip lambda(pN) = -lambda(N), and the carry of a column into the pairs (pA, pB) of gap 2p. Along
  row p's comb, the sign of the pair (m, pm +- 2).
- The laws in hand: Omega is additive on products (Mathlib `perm_primeFactorsList_mul`), and that decides all three.
- The visible mean per row is decided by counting one row's classes over a period p^k.
- The rough part is not decided by one row.

## 1.2 The flip and the carry (PROVED; `liou_flip`, `liou_mul`, `carry`)

For every row p and every member N >= 1, lambda(pN) = -lambda(N). For nonzero a, b,
lambda(ab) = lambda(a) lambda(b), with no coprimality needed.

Hence for every row p and every column n:

    sigma(n) = lambda(p(6n - 1)) lambda(p(6n + 1)),

a pair two p apart.

Also sigma(n) = lambda(36n^2 - 1): the column sign is the member sign of the product, and the two combs of row p are
the two roots of 36n^2 - 1 mod p.

## 1.3 The sign along the comb, each leg, for every row (PROVED)

- **Left comb**, p | 6n - 1, with 6n - 1 = pm:
  - sigma(n) = lambda(pm) lambda(pm + 2) = -lambda(m) lambda(pm + 2);
  - it reads the pair of forms (m, pm + 2);
  - m runs over m = -p mod 6.
- **Right comb**, p | 6n + 1, with 6n + 1 = pm:
  - sigma(n) = lambda(pm - 2) lambda(pm) = -lambda(m) lambda(pm - 2);
  - it reads (m, pm - 2);
  - m = p mod 6.
- **Off the comb**, p divides neither member: row p contributes no factor to sigma(n). The carry (1.2) still writes
  sigma(n) as the sign of the multiple-of-p pair (p(6n - 1), p(6n + 1)) of gap 2p.
- No row divides both members (`no_double`): p | a and p | a + 2 give p | 2.

## 1.4 What one row fixes (PROVED: the visible part; OPEN: the rough part)

The visible part of row p at column n is (-1)^(v_p(6n - 1) + v_p(6n + 1)). It is periodic in n with period p^k up to
the k-th power, and it is -1 exactly where p divides one member to an odd power.

Over a full period:
- P(v_p(6n - 1) = k) = p^(-k)(1 - 1/p) for k >= 1, the same for the right member, and the two events are disjoint.
  So the mean is

      (1 - 2/p) + 2 sum_{k >= 1} (-1)^k p^(-k)(1 - 1/p) = (p - 3)/(p + 1).

- Independent legs give ((p - 1)/(p + 1))^2.
- The ratio is 1 - 4/(p - 1)^2, and the covariance of the two legs' visible signs at row p is exactly -4/(p + 1)^2.

F5 is confirmed. Over a full period of the rows 5..c (CRT), the visible means multiply. The real one is
prod (p - 3)/(p + 1), the independent one is prod ((p - 1)/(p + 1))^2, and their ratio decreases to the constant
prod_{p >= 5}(1 - 4/(p - 1)^2), about 0.58.

The rough part: on its comb, row p passes the rough part of the member to the cofactor m, and the comb's sign is the
sign of the pair (m, pm +- 2). One row fixes nothing more. OPEN.

# Part 2. The kinds and the identity

## 2.1 Pre-registration

- The lemma is decided by the size of a product of three factors above c (kernel now).
- The identity is bookkeeping, given the lemma and lambda = -1, +1 at Omega = 1, 2.
- The forms of S1 and S2 are decided by the lemma.
- Bounds on |U|, S1 and S2 for every q come from the sieve (prior art).
- The sign sum on U is not decided by the laws in hand.

## 2.2 The lemma (PROVED; `omega_le_two`, `pow_le_prod`)

For every c and N: if every prime factor of N exceeds c and N < c^3, then Omega(N) <= 2. A list of factors all above c
has product at least c^(length).

## 2.3 The identity (PROVED)

Let I be any set of columns whose members are above c and below c^3. Each column of U_c(I) has both members open,
with Omega in {1, 2}. So U_c(I) splits into:
- T: two gears, sigma = +1;
- S1: a gear and a product of two gears, sigma = -1;
- S2: two products, sigma = +1.

Then |U| = T + S1 + S2 and sum_U sigma = T - S1 + S2, so

    2T = |U| + sum_U sigma - 2 S2.

The window (q < 6n - 1, 6n + 1 < q^2) with c >= q^(2/3) is one such I.

Check (`work/S/session85.py`): the owner's F2 rows at q = 31, 101, 1009 are reproduced exactly:

| q | \|U\| | T | S1 | S2 | sum of sigma |
|---|---|---|---|---|---|
| 31 | 65 | 30 | 31 | 4 | +3 |
| 101 | 394 | 201 | 156 | 37 | +82 |
| 1009 | 19,631 | 8,278 | 8,854 | 2,499 | +1,923 |

## 2.4 The forms (PROVED)

- **T:** columns with 6n - 1 = g and 6n + 1 = g + 2, both gears above c (twin columns).
- **S1:** g + 2 = g1 g2 (left member a gear), or g1 g2 + 2 = g (right member a gear), with three gears above c. The
  semiprime member lies in (c^2, c^3).
- **S2:** g1 m1 + 2 = g2 m2, with four gears above c and g1 <= m1, g2 <= m2. Both members lie in (c^2, c^3).

In the window with c = q^(2/3), both S1 and S2 need members above q^(4/3). Every open column with both members below
q^(4/3) is in T.

## 2.5 What the laws in hand give, for every q

- **Upper bounds.** |U|, S1 and S2 are each at most C |I| / ln^2 c. This is the upper-bound sieve of dimension 2, and
  of dimensions 3 and 4 for the forms of S1 and S2. Prior art: Selberg's sieve.
- **Lower bound on |U|.** The lower-bound sieve of dimension 2 reaches c up to N^(1/beta_2), about q^0.47 in the
  window, below q^(2/3). So nothing in hand bounds |U| below at c = q^(2/3).
- **The sign sum on U.** Nothing in hand bounds it.
- Sieve weights depend only on the divisors up to the level, so they give the columns with sigma = +1 and sigma = -1
  the same mass. Prior art: Selberg's sign example, and Chen 1973 (p + 2 with at most two factors), which bounds
  T + S1-type counts below.

## 2.6 The statement left, exact

On I (members in (c, c^3)), a twin column lies in I iff

    sum_U sigma > 2 S2 - |U|.

This is **equal** to "I holds a twin column". It is the identity of 2.3, so it is neither weaker nor stronger. It
asks for a one-sided margin: the mean sign on U must exceed 2 S2/|U| - 1. At q = 3163 that is -0.733 (observed +0.092).
At q = 1009 it is -0.745 (observed +0.098).

OPEN, with the exact statement: mean_U sigma > 2 S2/|U| - 1 on the window, for every q.

# Part 3. The carry

## 3.1 Pre-registration

- The carry law is decided by `liou_flip` (kernel).
- The leg of its pairs is decided by p mod 6.
- The log-scale statement of the window is the published theorem (seeding context below).
- (a) and (b) are decided as identities by `liou_flip` and `det_comb`. Any inequality they might force is not decided.

## 3.2 The carry law and its pair machine (PROVED; `carry`)

sigma(n) = lambda(a) lambda(a + 2p) with a = p(6n - 1), a + 2p = p(6n + 1).
- p = 1 mod 6: a = -1 mod 6. The pair starts on the left leg at column n' = pn - (p - 1)/6, and a + 2p = 6n' + 2p - 1.
- p = 5 mod 6: a = 1 mod 6. The pair starts on the right leg at n' = pn - (p + 1)/6, and a + 2p = 6(n' + (p + 1)/3) - 1.

The image is the set of pairs of gap 2p whose members are both multiples of p. On it, the sign of the gap-2p pair
equals the column sign.

## 3.3 Seeding context: the published theorem in the machine's words (not re-derived)

Tao 2016 (Forum Math. Pi 4, e8; arXiv 1509.05422), Theorem 1.3, applied with a1 = a2 = 6, b1 = 5, b2 = 7. That is the
columns n + 1, so b1, b2 >= 0, and a1 b2 - a2 b1 = 12 != 0. Both versions of the hypotheses hold.

With x = q^2/6 and w(x) = q, the log-weighted sign sum of the window, sum sigma(n)/n over the window, is o(ln q). The
steps, one line each:
1. Dilation by a prime p in a dyadic range, which is the carry of 3.2. Log weights make n -> pn an almost-symmetry,
   which is why the theorem is logarithmic.
2. Entropy decrement: a scale where the residues mod p carry little new information, so the p-average acts on almost
   independent residues.
3. Reduction to correlations of lambda with linear phases on short intervals.
4. Matomaki-Radziwill(-Tao): lambda has small averages, also twisted by linear phases, on almost all short intervals.

Gate F4: the ratios of the log sum to ln(n_hi/n_lo) are -0.142, -0.028, -0.001, +0.002 at q = 31, 101, 1009, 3163.
They agree with o(1).

## 3.4 The difference, exact

- **The theorem gives:** all columns of the window, weight 1/n, sum o(ln q), no rate (ineffective), and no
  information about any subset of density o(1).
- **Part 2 asks for:**
  - the columns of U only, a set of density about 1/ln^2 q in the window;
  - weight 1;
  - a one-sided fixed margin, mean_U sigma > 2 S2/|U| - 1 (about -0.73).

The margin is far weaker than o(1). The set, however, is a sieved set, and the theorem carries no information to
sieved sets. Its step 1 moves a column onto a comb of p, out of U_p.

## 3.5 What the real machine adds

**(a) The sign recursion across the cut (PROVED; `liou_flip`, `det_comb`).**
- Write a pair machine as two linear forms (A(n), B(n)) = (a1 n + b1, a2 n + b2) over a progression. Its determinant
  is a1 b2 - a2 b1, and it is 12 for the twin machine (6n - 1, 6n + 1).
- Passing to row p's comb on A (n = p j + n0, A = p A') gives the forms (A', B) in j, with the same determinant
  (`det_comb`), and the sign gains the factor -1 (`liou_flip`).
- Let S(F; c) be the sum of lambda(A) lambda(B) over the open set at cut c of the machine F, and let c+ be the next
  row p. Then

      S(F; c) = S(F; c+) - S(F_A^p; c) - S(F_B^p; c),

  where F_A^p and F_B^p are the comb machines of p on A and on B. The combs are disjoint (`no_double`; the relation
  uB - vA = 2 keeps p from dividing both).
- The recursion closes: on the family of pairs of linear forms of determinant 12, equivalently the pair machines
  M(u, v) = {(A, B): uB - vA = 2}, with u and v the products of the rows moved onto combs.
- Iterated to the top cut, each open set is a set of prime pairs. With members below c^3, the depth is at most 2 per
  member, and the recursion is exactly the identity of 2.3. Prior art: Buchstab 1937.

**(b) The relations the carry forces (PROVED as identities; OPEN as inequalities).**

    S1 = sum over gears g of [T(M(1, g)) + T(M(g, 1))],    S2 = sum over gears g1, g2 of T(M(g1, g2)).

Here T(M(u, v)) counts the prime pairs (A', B') with u B' - v A' = 2 in the scaled range, with the smaller factor
taken as the gear. So S1 and S2 of the twin machine are twin-type counts of the machines M(u, v). The carry forces
no inequality between T and the T(M(u, v)): each term is a nonnegative count of the same kind. "T(M(1, 1)) > 0
follows from relations among the T(M(u, v))" is OPEN.

**(c) Own candidates.**
1. sigma(n) = lambda(36n^2 - 1), PROVED (`liou_mul`). The two combs of a row are the two roots of one quadratic mod p.
   The sign question on U is the sign of one quadratic on its sieved set.
2. The carry does not act on U. It maps U_c into the comb of p, which leaves U_p. So no dilation symmetry is
   available on the sieved set. What the plain count on U needs in place of step 1 of 3.3 is OPEN.

# Part 4. The recorded bias

Pre-registered by the manager: "the two legs' signs are negatively linked because a row strikes one member of a
column and never both."

## 4.1 Do the laws in hand decide it?

- The visible part over a full period is decided (1.4).
- The prefix and the open set are not decided; they are measured here as a check.

## 4.2 The test

1. **Visible part, full period (PROVED).** The covariance is exactly -4/(p + 1)^2 per row. The real mean is
   prod (p - 3)/(p + 1), against prod ((p - 1)/(p + 1))^2. So the statement holds for the visible part over a full
   period.
2. **Rough part (PROVED).** On U every gear divides at most one member as well. In decoupled pairs of the same size,
   two members share a gear above c with chance at most sum_{g > c} 1/g^2 = O(1/(c ln c)). So the strike rule changes
   the rough sign link on U by O(1/(c ln c)).
3. **The prefix of F3 (check, q = 53, 579 columns, `work/S/session85.py`).** The owner's numbers are reproduced: S1 -51,
   left -63, right -37, independent +4.03, (1,1) 92, mixed 227, (2,2) 102. The baselines:
   - shift: left member of column n with right member of column n + k, k = 1..40, same size, legs decoupled. Mean
     sign +0.0013.
   - shift-coprime: the same, keeping only pairs with no common prime, so the strike rule is restored. Mean sign
     -0.0031.
   - real: mean sign -0.0881.

   The strike rule moves the decoupled mean by -0.0044 out of the -0.0894 gap. The visible part (rows up to 53) is
   linked positively on this prefix (mean V_L V_R +0.0225, against +0.0062 for the product of the means), and so is
   the rough part (+0.3644 against +0.3267).
4. **The window's open set (check, q = 101 and 1009).**

   | q | real | shift | shift-coprime | pooled independent sum | size-binned independent sum | real sum |
   |---|---|---|---|---|---|---|
   | 101 | +0.2081 | +0.1935 | +0.1843 | +68.3 | +80.7 | +82 |
   | 1009 | +0.0980 | +0.1005 | +0.0990 | +1,701 | +2,006 | +1,923 |

   At q = 1009 the real sum is within 0.001 per column of shift-coprime; the spread is 0.007 per column. The
   size-binned independent baseline exceeds the pooled one: the legs share their size, and the size decides how
   likely an open member is to be a product.

## 4.3 Adjudication

**Statement:** "the recorded bias of F3 is the strike rule's negative link."
- **Refuting instance:** at the q = 53 prefix, restoring the strike rule to decoupled same-size legs moves the mean sign
  by -0.0044. The real link is -0.0894. The visible part there is linked positively.
- **Counterpoint:**
  - The prefix is one sample of 579 columns, with spread 1/sqrt(579) = 0.042 per column. -0.0881 against -0.0031 is
    2.0 spreads.
  - The eight cuts of F3 are nested prefixes, not eight independent samples.
  - So the F3 deficit may be a fluctuation, and then there is no mechanism to find.
- **Adjudication:**
  - The statement is FALSE AS STATED at the q = 53 prefix: the strike rule accounts for about 5% of the deficit.
  - The full-period visible link stands (PROVED).
  - The F3 deficit itself is MEASURED at 2.0 spreads on one nested prefix, with no mechanism found.
  - On the window's open set at q = 1009 there is no link beyond the strike rule within the spread.

**The mechanism found instead:**
- Two links act on U: the shared size of the two members (positive), and the strike rule (negative, O(1/(c ln c)) on
  the rough part).
- At q = 101 and 1009 the real sum sits between the pooled and the size-binned independent baselines.
- Twins are fewer than for independent legs by the factor prod (1 - 2/p)/(1 - 1/p)^2, the local twin factor. Prior
  art: Hardy-Littlewood.

## 4.4 Bearing on Part 2

Same-size independent legs give mean_U sigma = average of (2 pi_L - 1)(2 pi_R - 1), with pi the share of prime
members at that size. That average is >= 0 when pi_L and pi_R lie on the same side of 1/2. The strike rule lowers it
by O(1/(c ln c)). Both are far above the margin -0.73.

So the statement left in Part 2 is the claim that the open set's legs stay close to same-size independence, within a
margin of about 0.73 per column. OPEN, with the exact statement in 2.6.

# 5. The kernel: `LineSK46Sign`

`C:/dev/primes/proofs/LineSK46Sign.lean` (imports `LineSK45Cut`) has 8 theorems and one definition:
- `liou`, the member sign (definition);
- `omega_mul`, `liou_mul`, `liou_flip`, `carry`: Part 1 and 3.2;
- `no_double`: 1.3 and 3.5(a);
- `pow_le_prod`, `omega_le_two`: 2.2;
- `det_comb`: 3.5(a).

Built alone with one thread: exit 0 and an empty log on the second build. The first build failed on a Mathlib name
(`perm_primeFactorsList_mul`) and a coefficient.

Audit (`LineSAxioms.lean` regenerated): 566 theorems in 49 files, 0 sorryAx, 0 errors. Of the new theorems, 7 use the
three axioms and `pow_le_prod` uses propext only. Output: `work/S/session85_axioms.txt`.

Runs this session: `work/S/session85.py`, seconds. It covers the F2 gates at q = 31, 101, 1009, the F3 gate at
q = 53, and the shift baselines. Nothing larger was run.

## 6. The ledger of line S, sessions 50 to 85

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

FALSE AS STATED this session: "the recorded bias of F3 is the strike rule's negative link". Instance: the q = 53 prefix
(579 columns). Restoring the strike rule to decoupled same-size legs moves the mean sign by -0.0044, against a gap of
-0.0894. After the counterpoint (2.0 spreads on one nested prefix), it is adjudicated as refuting that statement at
that prefix only. The full-period visible link is PROVED, and the F3 deficit is MEASURED with no mechanism found.

## 7. Where line S stands

PROVED in the kernel this session: `LineSK46Sign` (8 theorems). The kernel holds 566 theorems in 49 files.

The sign of a column is an object of line S. On members in (c, c^3), a twin column in I is exactly
mean_U sigma > 2 S2/|U| - 1, a one-sided margin of about -0.73 per column at q = 1009 and 3163.
- The published log-scale theorem covers all columns of the window, with no rate. It carries nothing to the sieved
  set U.
- The sign recursion closes on the pair machines M(u, v) of determinant 12. As inequalities it is OPEN.
- (Z1), (Z2) and FW(q) stay OPEN.

## 8. Next test (proposal)

Argument first: the margin statement on U. Find a lower bound for mean_U sigma, or a direct lower bound for T, from
the recursion of 3.5(a) stopped at depth 1. That is the S1 terms T(M(1, g)) and T(M(g, 1)), against S2 summed over
M(g1, g2). Check whether an upper bound on S2/|U| below 1/2 is in reach of the upper-bound sieve of dimension 4 on
the four-gear forms of 2.4.

## 9. Prior art

- Selberg's sieve and sign example; the lower-bound sieve limit.
- Chen 1973.
- Buchstab 1937.
- Tao 2016 (logarithmic two-point Chowla).
- Matomaki-Radziwill.
- Hardy-Littlewood (the local twin factor).

