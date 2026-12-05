# Session 76. Line S: candidates for a third kind of control

Date: 2026-12-05. Owner's check of session 75: 0 differences.
- LineSK36Life was rebuilt alone, with 8 theorems on the three axioms.
- At q = 7, 11 and 13 the only shift and the only reflection centre that keep the aligned set are 0 mod P.
- Root-machine alignment agrees with "6n - 1 and 6n + 1 both prime" at every column n < 20,000.
- A prime lies in (q, sqrt(6P)] at q = 7..31.

The owner's choice: the third kind of control, by argument. The owner-side facts D1 to D6 are the data. No runs this
session beyond re-checking a step's statement at small size in seconds.

## 0. What the kernel laws decide, and the one small re-check (written before any work)

The kernel laws do not decide the row rules of the curves. Those need quadratic reciprocity and the cyclic groups of
order p - 1 and p + 1. The argument decides them for every row:
- D1 and D2 by Legendre symbols;
- the cubic levels by writing x = u + 1/u, which turns T into u -> u^3.

The step identities of D5, the coprimality along a T-orbit and the linear family are polynomial identities and
divisibility, so they are decided by the kernel laws plus ring arithmetic. They go to the kernel (`LineSK37Curve`).

Re-check at small size, the general level rule at k = 3:
- Statement: X = T(T(T(3t))) is struck on a leg by row p iff p = +-1 mod 81, with 27 classes of t per leg.
- Prediction: 0 exceptions over the 428 rows 5..3000. Refutation: any row with another count; the child then is to
  find where the u + 1/u argument fails.
- Result: 0 exceptions; live rows 163, 487, 647, 809, 811, 971, 1297, 1459, 1619, 1621, 1783, 2267, 2269, 2591, 2593,
  2753, 2917, each = +-1 mod 81. Along the orbits of t = 1..200 (levels 0..3), 0 (t, row) pairs with a row striking
  two levels. Script: `work/S/session76.py`.

## 1. The three candidates of session 75, and the Fermat family

A construction of columns is a family n = f(m). Row p decides the family when it strikes at no m (silent) or at every
m. The question for each candidate: which rows it decides, and of what size.

**1a. A congruence (PROVED, kernel `linear_live`).** n = a m + b. A row p that does not divide a strikes the family:
6(a m + b) - 1 = 0 mod p has the one solution m = (1 - 6b)/(6a), and likewise on the right leg, so p strikes 2
classes of m. A congruence decides exactly the rows dividing its modulus a. That is membership again; with a = P it
is the B2 carry of session 75.

**1b. A reflection outside the symmetry group (PROVED, written).** n -> c - n applied to the columns n = r + P m of
machine q gives c - r - P m, a linear family with modulus P. By 1a it decides only the rows of P, and at those rows
it keeps alignment iff c = 0 mod p (session 75, 1.3). It decides no row above q.

**1c. A product (PROVED, written).** 6n + 1 = (6a - 1)(6b - 1) with a, b >= 1 puts the row factors of 6a - 1 on the
right leg at every b, so that leg is struck by construction. As a family in b, n = (6a - 1) b - a is linear, so by
1a every other row is live. The product decides rows by striking them.

**1d. The Fermat family n = 2 m^k, k = lcm(p - 1 : p in 5..31) = 55440 (PROVED, written).**
- At a row p with (p - 1) | k, Fermat gives m^k = 0 or 1 mod p, so n = 0 or 2 mod p. Then 6n -+ 1 = -+1 (open) or
  11, 13 mod p, which are struck only by the rows 11 and 13. So every row p with (p - 1) | k is decided.
- These rows are bounded: (p - 1) | k gives p <= k + 1.
- The columns are huge: for m >= 2, n >= 2^(k+1), so the root sqrt(6n + 1) > 2^(k/2) > 2(k + 1).
- Bertrand puts a prime p' in (k + 1, 2(k + 1)], below the root. There p' - 1 > k, so Fermat does not decide p'.
- So a congruence in the exponent decides only the rows of {p : (p - 1) | k}, and the family's root lies far above
  them.
- Beyond Fermat, 2 m^k is a curve of degree k. Its other rows follow the power-residue rule: row p strikes the left
  leg iff 1/12 is a d-th power residue for d = gcd(k, p - 1), and the right leg likewise with -1/12. That is the
  mechanism of section 2.

Summary of section 1: every affine construction (congruence, shift, reflection) decides exactly the rows of its
modulus. A product decides rows by striking them. A row of any size can be silent only on a family of degree >= 2.
So the third kind of control has to come from the curves.

## 2. Columns on a curve

### 2a. The row rules for every row (PROVED, written)

**D1, n = m^2.**
- Row p >= 5 strikes the left leg iff 6m^2 = 1 mod p is solvable. That holds iff (6/p) = 1, and then at 2 classes.
- Row p strikes the right leg iff (-6/p) = 1, and then at 2 classes.
- By reciprocity: (2/p) = 1 iff p = +-1 mod 8; (3/p) = 1 iff p = +-1 mod 12; (-1/p) = 1 iff p = 1 mod 4.
- By p mod 24:

| p mod 24 | (2/p) | (3/p) | (6/p) | (-6/p) | classes (left, right) |
|---|---|---|---|---|---|
| 1 | + | + | + | + | (2, 2) |
| 5 | - | - | + | + | (2, 2) |
| 7 | + | - | - | + | (0, 2) |
| 11 | - | + | - | + | (0, 2) |
| 13 | - | + | - | - | (0, 0) |
| 17 | + | - | - | - | (0, 0) |
| 19 | - | - | + | - | (2, 0) |
| 23 | + | + | + | - | (2, 0) |

So D1 holds for every row. The silent rows on both legs are p = 13, 17 mod 24.

**D2, n = 5m(6m + 1).**
- The legs are 180m^2 + 30m -+ 1, with discriminants 1620 = 18^2 . 5 and 180 = 6^2 . 5.
- For p >= 7 the discriminant is a nonzero square times 5. So a leg has 2 roots iff (5/p) = 1, which holds iff
  p = +-1 mod 5, and none otherwise.
- Row 5: both legs are -+1 mod 5, so row 5 is silent.
- Both legs carry the same square class 5, which is why they have the same live rows.

**The cubic levels: X = T^k(3t), T(x) = x^3 - 3x. Row p is live iff p = +-1 mod 3^(k+1), with 3^k classes of t per
leg.**

Proof, for every row p >= 5 and every k >= 1:
1. Since 3 is invertible mod p, x = 3t runs over all residues as t does, so count roots in x.
2. Every residue x is u + 1/u with u^2 - x u + 1 = 0. The roots u lie in F_p, so u^(p-1) = 1. Otherwise they are a
   conjugate pair in F_(p^2) with product 1, so u^(p+1) = 1. So u lies in the cyclic group of order p - 1 or the one of
   order p + 1, and u, 1/u give the same x.
3. T(u + 1/u) = u^3 + u^-3, so T^k(u + 1/u) = u^(3^k) + u^-(3^k).
4. T^k(x) = 1 iff w = u^(3^k) satisfies w + 1/w = 1, i.e. w^2 - w + 1 = 0, i.e. w has order 6.
   T^k(x) = -1 iff w^2 + w + 1 = 0, i.e. w has order 3.
5. If u has order r, then u^(3^k) has order r / gcd(r, 3^k). That equals 6 iff r = 2 . 3^(k+1), and equals 3 iff
   r = 3^(k+1).
6. Elements of order 3^(k+1) (or 2 . 3^(k+1)) exist in one of the two groups iff 3^(k+1) divides p - 1 or p + 1, i.e.
   iff p = +-1 mod 3^(k+1). Then there are phi(3^(k+1)) = 2 . 3^k of them. They form 3^k pairs {u, 1/u}, and distinct
   pairs give distinct x. So there are 3^k roots per leg, all simple; otherwise there are none.

k = 1 is D3 (p = +-1 mod 9, 3 classes per leg) and k = 2 is D4 (p = +-1 mod 27, 9 classes). The re-check at k = 3 in
section 0 matches: 0 exceptions. A consequence: every prime factor of T^k(3t) -+ 1 is = +-1 mod 3^(k+1). (5777 = 53 .
109 at k = 2: 53 = -1, 109 = 1 mod 27.)

Prior art: x^3 - 3x -+ 1 are the cyclic cubics of conductor 9, and T^k is the Chebyshev (Dickson) polynomial of
degree 3^k. The legs split in the real subfield of the 3^(k+1)-th roots of unity.

### 2b. The cost (PROVED, written; prior art Frobenius, Chebotarev, Burnside)

**The mean is fixed.** The number of struck classes of row p on a leg is the number of roots mod p of the leg
polynomial 6f(m) -+ 1. Averaged over rows by density, that number equals the count of irreducible factors of the
polynomial over Q (prior art: Frobenius, Chebotarev). So the mean number of struck classes per row is r_L + r_R, the
number of irreducible factors of the two legs.
- It is exactly 2 when both legs are irreducible, for every family of every degree.
- It is more when a leg factors; that is the product of 1c, whose leg is struck.
- From the row rules:
  - D1: 4/4 + 2/4 + 2/4 + 0/4 = 2.
  - D2: 4 on a share of 1/2 = 2.
  - Level k: 2 . 3^k on a share of 2/phi(3^(k+1)) = 3^-k = 2.
- The owner's D6 means (1.977, 1.935, 1.991, 1.977 over rows 5..3000) are the finite-range values of this 2.

A curve does not lower the total blocking. It moves the blocking off the silent rows and onto the live ones, which
strike more classes each.

**How large the silent share can be.** Take a leg irreducible of degree d with Galois group G acting on its d roots.
- The share of rows silent on that leg is the share of elements of G that fix no root.
- By Burnside the mean number of fixed roots is 1, and no element fixes more than d. So the share of elements with a
  fixed root is at least 1/d.
- So the share of rows silent on a leg is at most 1 - 1/d.
- Equality holds iff the only element with a fixed root is the identity, i.e. G acts regularly, |G| = d, and every
  live row splits the leg completely (strikes d classes).
- Silent on both legs is at most silent on one: at most 1 - 1/d. Equality needs both legs to split completely in the
  same field of degree d.
- How the families compare with the bound:
  - D2 (d = 2, both legs in Q(sqrt 5)): 1/2, the maximum.
  - Level k (d = 3^k, both legs in the cyclic field of degree 3^k): 1 - 3^-k, the maximum.
  - D1 (d = 2, legs in the two different fields Q(sqrt 6), Q(sqrt -6)): 1/4.
  - The owner's counts 108, 221, 286 and 381 of 428 match 1/4, 1/2, 2/3 and 8/9.

So the third kind of control exists. It is **silence by the row's own residue class**: a row decided at every size,
with no modulus. It is the Frobenius class of the row in the field of the legs. For degree d it covers at most a share
1 - 1/d of rows. The live rows then carry d classes each, so the mean stays 2.

### 2c. In session 75's terms (PROVED, written)

Column n = X/6 on the level-k curve has numbers X - 1, X + 1. Rows 2 and 3 never divide them, since X = 0 mod 6
(`six_dvd_T_three`, `six_dvd_T`).
- **The rows an alignment on the curve still has to pass:** the live rows p = +-1 mod 3^(k+1) up to sqrt(X + 1). The
  silent rows are passed by construction at every size, and B5 takes the rows above the root.
- **The root machine on the curve:** the live rows up to floor(sqrt(X + 1)).
- **root_iff_twin on the curve:** X - 1 and X + 1 are both prime iff no live row p <= sqrt(X + 1) divides
  X^2 - 1. Equivalently, both numbers are products of primes = +-1 mod 3^(k+1), and neither has such a factor below
  its root.
- **The machine in the coordinate t:** each live row p blocks 2 . 3^k of the p classes of t.

### 2d. The step T as a carry (PROVED, kernel and written; one FALSE AS STATED)

**What the step accounts for (kernel).**
- `T_sub_two`, `T_add_two`: T(X) - 2 = (X - 2)(X + 1)^2 and T(X) + 2 = (X + 2)(X - 1)^2.
- `T_sub_one`, `T_add_one` (D5).
- `step_coprime`: a prime p >= 5 dividing X^2 - 1 divides neither T(X) - 1 nor T(X) + 1.
  - The mechanism: X = 1 mod p gives T(X) = -2, and X = -1 gives T(X) = 2. The numbers T(X) -+ 1 are then -3, -1 or
    1, 3 mod p, and p >= 5 divides none of them.
- `orbit_neg_two`, `orbit_two`, `orbit_coprime`: +-2 are fixed by T. So once a level is +-1 mod p, every later level
  is -+2 mod p, and **along one orbit X, T(X), T(T(X)), ... a row p >= 5 strikes at most one level.**

**What the step decides at level k + 1:**
1. every row not = +-1 mod 3^(k+2), at every size, for the whole family (2a);
2. every row dividing X^2 - 1, i.e. the rows already spent on the level below (`step_coprime`), and by
   `orbit_coprime` every row spent at any earlier level of the orbit.

**What it leaves:** the live rows p = +-1 mod 3^(k+2) with p <= sqrt(T(X) + 1) that divide no number of an earlier
level of the orbit. It reaches its root at a column iff that set is empty, and then T(X) -+ 1 is a twin pair (2c).

**The orbit in the u-coordinate (PROVED, written).** Write 3t = u + 1/u mod p, with u of order r in the cyclic group
of order p - 1 or p + 1. The step is u -> u^3. By 2a, step 5, row p strikes level i of the orbit of t iff r = 3^(i+1)
or 2 . 3^(i+1).
- So row p strikes the orbit of t at exactly one level, i = v_3(r) - 1, when r is 3^e or 2 . 3^e with e >= 1, and
  at no level otherwise.
- Let 3^a be the power of 3 in whichever of p - 1, p + 1 is divisible by 3 (exactly one is).
- Then row p strikes the whole orbit, over all levels together, at 3^a - 1 classes of t: the pairs {u, 1/u} with
  u^(2 . 3^a) = 1, u != +-1. This equals the level sum, 2 + 6 + ... + 2 . 3^(a-1) = 3^a - 1.
- A row with a = 1 (most rows) strikes only level 0, at 2 classes.

**The T carry never reaches its own root at the level of the family (PROVED, written).** For every k >= 0 and every
t >= 3, the root of the level-(k+1) column at t lies above a live row of that level.
1. Put b = T^k(3) and a = T^k(3t). Then a >= b^2. For k = 0: 3t >= 9. Step: T is increasing on [1, oo), and
   T(b^2) - (T(b) + 1)^2 = 6b^4 - 2b^3 - 12b^2 + 6b - 1 > 0 for b >= 3. So T(a) >= (T(b) + 1)^2 >= T(b)^2.
2. So the column X' = T^(k+1)(3t) has X' >= (Z + 1)^2 with Z = T^(k+1)(3).
3. Z - 1 > 1 has a prime factor p <= Z - 1 < sqrt(X' + 1). By 2a, p = +-1 mod 3^(k+2), so p is live at level k + 1.
   This is the analogue of session 75's B2 statement: residue-class silence leaves a live row below every root.

**FALSE AS STATED:** "the T carry decides every row up to its new root at every column".
- Instance: t = 1, level 1 -> 2.
- The level below is X = 18, with 17 and 19 both prime.
- The next level is T(18) = 5778, with root 76.
- Row 53 = -1 mod 27 is live at level 2, does not divide 18^2 - 1 = 17 . 19, is below 76, and divides
  5777 = 53 . 109.

## 3. The window-free form with the curves in hand

The weakest statement that gives an alignment no row can block, above every bound:

**(C_k) For a fixed level k >= 1, there are columns t above every bound with T^k(3t) - 1 and T^k(3t) + 1 both prime.**
Equivalently, by 2c, no live row p = +-1 mod 3^(k+1) up to sqrt(X + 1) divides X^2 - 1. OPEN.

The orbit form: (C_orb) for infinitely many t, some level j of the orbit of t has no live row up to its root with
u-order 3^(j+1) or 2 . 3^(j+1). OPEN. It is implied by (C_k) at any one k, and it implies the target.

**Where the construction stops.** Step 2d: the carry of the live rows. The curve adds a third control to the two of
session 75:

| control | rows it decides | size |
|---|---|---|
| membership (a congruence on t) | the live rows dividing the modulus | up to q |
| size (B5) | the rows above sqrt(X + 1) | above the root |
| silence (2a, 2b) | the rows outside +-1 mod 3^(k+1) | every size, share 1 - 3^-k |
| spending (`orbit_coprime`) | the rows that struck an earlier level of the orbit | the prime factors of the earlier levels |

What is left at one column is the live, unspent rows between q and sqrt(X + 1). They are a share 3^-k of all rows,
each blocking 2 . 3^k classes of t, so by 2b the mean blocking is the same 2 per row. An approach to (C_k) needs a
fourth control over exactly those rows: a construction of t that keeps u_p, the u-coordinate of 3t mod p, off the
orders 3^(k+1), 2 . 3^(k+1) for every live p up to the root, without adding those p to the modulus.

## 4. The kernel: `LineSK37Curve`

`C:/dev/primes/proofs/LineSK37Curve.lean` imports Mathlib, namespace `LineS`. It has 13 theorems:
- `T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one`;
- `six_dvd_T`, `six_dvd_T_three`;
- `not_dvd_small_int`, `step_coprime`;
- `T_modEq`, `orbit_neg_two`, `orbit_two`, `orbit_coprime`;
- `linear_live`.

Built alone with one thread: exit 0, empty log. The first build had an unknown identifier in `not_dvd_small_int`,
rewritten through `Int.natCast_dvd`, and a `haveI` style warning, changed to `have`.

Audit (`LineSAxioms.lean`, regenerated): 516 theorems in 40 files, 0 sorryAx, 0 errors. Of the 13 new theorems:
- 8 use propext, Classical.choice and Quot.sound;
- 5 use propext and Quot.sound only (the four step identities and `six_dvd_T`).

Output: `work/S/session76_axioms.txt`.

## 5. The ledger of line S, sessions 50 to 76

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

FALSE AS STATED this session: "the T carry decides every row up to its new root at every column" (t = 1, level
1 -> 2: row 53 = -1 mod 27 divides 5777 = T(18) - 1 and does not divide 18^2 - 1 = 17 . 19).

## 6. Where line S stands

PROVED in the kernel this session: `LineSK37Curve` (13 theorems). The kernel holds 516 theorems in 40 files.

The third kind of control is found and proved: silence by the row's residue class on a curve. It decides rows of every
size with no modulus. On the cubic level k it covers every row outside +-1 mod 3^(k+1), a share 1 - 3^-k, which is the
maximum for degree 3^k. Its cost is fixed: the live rows strike 3^k classes per leg, and the mean stays 2 per row. A
fourth control, spending, comes from the orbit: a row strikes at most one level of an orbit.

The line stands at (C_k): for a fixed k >= 1, columns t above every bound with T^k(3t) -+ 1 both prime. That is, no
live, unspent row up to sqrt(X + 1) divides X^2 - 1. OPEN.

The main line stands at FW(q). OPEN.

## 7. Next test

Argument first, in the u-coordinate. Row p is a cyclic group of order p -+ 1, the column is u_p (3t = u_p + 1/u_p),
and the step is cubing. Level j of the orbit of t is blocked by p iff u_p has order 3^(j+1) or 2 . 3^(j+1).

Pre-register: write, as a construction, which t keep u_p off those two orders for every live p up to the root of
level j, without p in the modulus, at one fixed j (the cubic, j = 1). Decide first whether the kernel laws and
2a/2d already decide it.

Main line: (K) at q = 31 (deferred).

## 8. Prior art

- Fermat's little theorem and Bertrand's postulate (1d).
- Quadratic reciprocity (D1, D2).
- Chebyshev and Dickson polynomials, and the cyclic cubics of conductor 9 (2a).
- Frobenius, Chebotarev and Burnside (2b).
- Bunyakovsky, Schinzel's Hypothesis H and Bateman-Horn for prime pairs of polynomial values ((C_k)).

