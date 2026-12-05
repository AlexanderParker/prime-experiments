# Session 77. Line S: the cubic level in the u-coordinate

Date: 2026-12-05. Owner's check of session 76: 0 differences. The owner's results:
- LineSK37Curve was rebuilt alone with 13 theorems: 5 on propext and Quot.sound, 8 on the three axioms.
- Level 3: 17 of 428 rows live.
- No row strikes two levels of one orbit (levels 0..6).
- The rule "3^a - 1 classes over all levels" holds.
- The u-order rule holds at rows 5..397 (13,882 cases).
- The root inequality holds at k = 0..3, t = 3..39.
- The Fermat family: 43 rows decided, the largest 55441, and only 11 and 13 can strike.

Wording note accepted: `linear_live` gives one struck class per number a m + b. The "2 classes of m" of session 76 is
one class on each leg.

The owner's choice: the cubic level in the u-coordinate, by argument. The facts E1 to E6 are the owner's data.

Notation:
- x = 3t, and X = T(x) = x^3 - 3x.
- The right leg X + 1 is struck by row p where x^3 - 3x + 1 = 0 mod p; the left leg X - 1 where x^3 - 3x - 1 = 0.
- Live rows: p = +-1 mod 9.
- x = u + 1/u. For a live row, G is the cyclic group that contains the elements of order 9: G = F_p^* (order
  m = p - 1) when p = 1 mod 9, and the norm-one group of F_(p^2) (order m = p + 1) when p = -1 mod 9.
- By session 76, 2a: the right leg is struck iff u has order 9, and the left iff u has order 18.

## 1. Pre-registration: what the kernel laws and session 76 already decide

Session 76, 2a and 2c decide the strike rule exactly: a column is a twin pair iff no live row up to its root has u_p
of order 9 or 18. So the construction asked for (which t keep u_p off those orders) restates (C_1) unless a control
is found that decides rows without striking them one by one. Session 76 does not decide E1 to E4. They follow from
the identities T(x) -+ 2 = (x -+ 2)(x +- 1)^2 and T(y^2 - 2) = T(y)^2 - 2, so they are decided by ring arithmetic in
F_p and go to the kernel. Existence of columns of E5's kind above every bound is not decided by any law in hand.

Re-checks, run with this write-up (`work/S/session77.py`, seconds):
- the cycle identity of E1, as polynomials;
- the exact count of 3a over the 142 live rows 5..3000;
- the columns t <= 60 with no row left.

## 2. E1 to E4 for every live row

**E1 (PROVED, kernel `Tc_neg`, `Tc_S`, `S_cycle`).**
- T(-x) = -T(x), so the turn swaps the legs, and the left struck classes are the negatives of the right ones.
- T(y^2 - 2) = T(y)^2 - 2. So T(y) = -1 gives T(y^2 - 2) = -1: the step S(y) = y^2 - 2 maps struck classes of the
  right leg to struck classes of the right leg.
- S(S(S(y))) - y = (y - 2)(y + 1)(y^3 + y^2 - 2y - 1)(y^3 - 3y + 1), so S has period 3 on the roots of
  y^3 - 3y + 1.
- In u: S is u -> u^2. On the elements of order 9 the classes {u, 1/u} run u, u^2, u^4, then u^8 = 1/u, which is
  the same class: one cycle of length 3. The cycle is the class of 2 in (Z/9)^*/{+-1}, which has order 3.

**E3 (PROVED, kernel `right_squares`, `left_squares`).**
- On the right leg, x^3 - 3x + 1 = 0 gives (x + 2)(x - 1)^2 = 1 and 3(2 - x)(x + 1)^2 = 9.
  - So x + 2 = (1/(x - 1))^2 and 3(2 - x) = (3/(x + 1))^2.
  - Here x != 1 because the cubic there is -1, and x != -1 because it is 3.
- On the left leg, (2 - x)(x + 1)^2 = 1 and 3(x + 2)(x - 1)^2 = 9.

**E2 (PROVED, kernel `right_type`, `left_type`, plus one prior-art line).**
- The two squares of E3 multiply to (x + 2) . 3(2 - x) = -3(x^2 - 4). So -3(x^2 - 4) is a nonzero square on both
  legs.
- Hence x^2 - 4 is a square iff -3 is. By reciprocity, (-3/p) = 1 iff p = 1 mod 3.
- So x^2 - 4 is a nonzero square when p = 1 mod 9, and a non-square when p = -1 mod 9.
- E2 is therefore a consequence of E3.

**E4 (PROVED, kernel `band`).**
- At x = -2, -1, 0, 1, 2 mod p the value T(x) is -2, 2, 0, -2, 2. Then T(x) -+ 1 is +-1 or +-3, which no p >= 5
  divides.
- In u these classes are u = +-1 (x = +-2), u of order 4 (x = 0) and u of order 3 or 6 (x = +-1). None of these
  orders is 9 or 18.
- On the column, x = 3t is in the band at p iff p divides t(9t^2 - 1)(9t^2 - 4).

**E2 and E3 in the u-coordinate: two controls (PROVED, written).** The 2b of session 76 asked whether they are one
control or two.
- *The group (E2).* x^2 - 4 = (u - 1/u)^2. If u is in F_p, then u - 1/u is in F_p and x^2 - 4 is a square. If u lies
  in the norm-one group and not in F_p, then (u - 1/u)^p = -(u - 1/u). So u - 1/u is a square root outside F_p, and
  x^2 - 4 is a non-square. So E2 says: u_p lies in G, the group that holds the orders 9 and 18.
- *The square class (first condition of E3).* x + 2 = (u + 1)^2/u.
  - In F_p^*, x + 2 is a nonzero square iff u is a square.
  - In the norm-one group, if u = w^2 there, then x + 2 = (w + 1/w)^2 with w + 1/w in F_p, a square. If u is a
    non-square there, then u = w^2 with w^(p+1) = -1, so (w + 1/w)^p = -(w + 1/w), and x + 2 is a non-square.
  - So in both groups: x + 2 is a nonzero square iff u is a square in its group.
  - At a struck class u has odd order 9. So u = (u^5)^2, and the square root y = u^5 + u^-5 of x + 2 is again a
    struck class: it is the predecessor of x in the E1 cycle.
- *The second condition of E3* is the product of the first condition and E2.

So E2 and E3 are two independent controls: the group of u_p, and the square class of u_p in that group.

## 3. The exact strike rule at one column, in the u-coordinate

**The layers (PROVED, written).** Let m = |G| and write u = prod of u_l, one component per prime l dividing m
(the Sylow components). Then u has order 9 iff u lies in G, u_l = 1 for every prime l != 3 dividing m, and u_3 has
order exactly 9. Order 18 is the same with u_2 of order 2. Each condition is a layer. The share of the classes x mod p
each layer leaves:

| layer | condition on u_p | share of classes x left | read from the column by |
|---|---|---|---|
| group (E2) | u in G | about 1/2 | the quadratic character of x^2 - 4 |
| first square (E3) | u a square in G | 1/2 of that | the quadratic character of x + 2 |
| deeper powers of 2 | u a 2^b-th power, b = 2..v_2(m) | 1/2 per step | the square-root walk y^2 = x + 2 (the E1 cycle run backwards), a Frobenius in K(i, eta^(1/4)), ... |
| odd l != 3 | u an l^(v_l(m))-th power | 1/l^(v_l(m)) | a Frobenius in K(zeta_l, eta^(1/l)) |
| the cube | 3-part of u of order exactly 9 (3^a exactly divides m) | 6/3^a | a Frobenius in K(zeta_3, eta^(1/3)), ... |

Here K = Q(sqrt(x^2 - 4)) and eta = (x + sqrt(x^2 - 4))/2. All the layers together leave 3 classes per leg.

**Exact count of the quadratic layer (PROVED, written; re-checked).** At a live row, the number of classes x mod p at
which x + 2 and 3(2 - x) are both nonzero squares is

    (p - 3 - (3/p) - (-3/p)) / 4.

It is the sum of (1 + chi(x + 2))(1 + chi(3(2 - x)))/4 over x != +-2, using:
- sum chi(x + 2) = -1;
- sum chi(3(2 - x)) = -chi(3);
- sum chi(3(4 - x^2)) = -chi(-3), the sum of a quadratic character over a quadratic with nonzero discriminant.

At p = 19 it gives 4/19 = 0.2105, the owner's minimum 0.211; at p = 17, 4/17. The re-check found 0 exceptions over
the 142 live rows 5..3000. The left-leg count is the same, by the turn.

**The u-coordinate is global (PROVED, written).** For the column x, put eta = (x + sqrt(x^2 - 4))/2. It is a unit of
norm 1 of the real quadratic field K = Q(sqrt(9t^2 - 4)), with x = eta + 1/eta.
- Then u_p is eta mod p, for every row at once.
- X + 1 = eta^-3 Phi_9(eta) and X - 1 = eta^-3 Phi_18(eta), where Phi_d is the d-th cyclotomic polynomial.
- E2 says p splits in K (when p = 1 mod 9) or stays prime in K (when p = -1 mod 9).
- E3 says p splits in K(sqrt eta) = Q(sqrt(x + 2), sqrt(x - 2)), because sqrt eta = (sqrt(x + 2) + sqrt(x - 2))/2.

**Which layers the column gives as residue classes of p (PROVED, written).**
- The group and first-square layers are Frobenius conditions in the biquadratic field Q(sqrt(x + 2), sqrt(x - 2))
  together with Q(sqrt 3). That field is abelian over Q. By reciprocity these layers are residue classes of p mod
  12(9t^2 - 4).
- So at a given column, the rows that pass the quadratic layer form a fixed set of classes of p. **The column decides
  them, with no p in a modulus on t.**
- At a column where the characters chi(x + 2), chi(2 - x) and chi(3) are independent on the live rows:
  - the right leg needs chi(x + 2) = 1 and chi(2 - x) = chi(3);
  - the left leg needs chi(2 - x) = 1 and chi(x + 2) = chi(3).
  - So 1/4 of the live rows pass on each leg, 1/8 on both, and 3/8 on at least one (Dirichlet). The quadratic
    layer decides 5/8 of the live rows at such a column.
- The cube and odd l layers live in K(zeta_l, eta^(1/l)). Complex conjugation fixes eta (K is real) and acts on
  zeta_l by -1, so it acts on the Kummer group by -1, which is not 1 mod l. So that field is non-abelian over Q
  whenever eta is not an l-th power. Its splitting conditions are Frobenius conditions outside the abelian part:
  the column gives them only through that field.
- The deeper 2-layers live in K(i, eta^(1/4)), .... The same argument with i applies: complex conjugation conjugates
  v -> iv to its inverse, so the field is non-abelian over Q when eta is not a square in K(i).

**Power structure of eta decides a layer at every row (PROVED, written).**
- If eta = epsilon^l in K, then epsilon is a unit of norm 1 and y = epsilon + 1/epsilon is an integer with
  x = D_l(y), where D_l is the Dickson polynomial (T = D_3).
- Then u_p is an l-th power at every row:
  - for l = 3, the 3-part of u_p has order at most 3^(a-1), so every row with 9 exactly dividing p -+ 1 is silent.
    This is session 76's level 2: x = T(y).
  - for l != 3, the l-layer is passed at every row.
- The columns x_n = D_n(x) built from one unit (x_n = eta^n + eta^-n) have X_n + 1 = prod Psi_d over the d dividing
  9n and not 3n, where Psi_d = eta^(-phi(d)/2) Phi_d(eta) is an integer and |Psi_d| > 1.
  - Psi_d is an integer because Phi_d is palindromic, so Psi_d is a polynomial in x with integer coefficients.
  - |Psi_d| > 1: |Phi_d(eta)| > (eta - 1)^phi(d) >= eta^(phi(d)/2) for eta >= (3 + sqrt 5)/2, i.e. x >= 3.
- When n has a prime factor l != 3, both d = 9n and d = 9n/l occur, so the right leg X_n + 1 is composite by
  construction.
- So a family built from one unit can be a twin pair only at n = 3^j, which is the T-orbit of session 76. This is the
  algebraic factorization of Lucas sequences (prior art).

## 4. The construction: which t are decided, which rows are left

**At column t, decided with no p in a modulus on t (PROVED, kernel and written):**
1. silence (session 76): p not = +-1 mod 9, at every size;
2. size (B5): p > root;
3. the band (E4): p dividing t(9t^2 - 1)(9t^2 - 4), the column's own neighbours;
4. the quadratic layer (E2, E3): p whose quadratic characters at x + 2, 2 - x and 3 fail on both legs. These are
   residue classes of p mod 12(9t^2 - 4), read from the column.

**Left:** L(t) = the live rows p <= root, not in the band, passing the quadratic layer on at least one leg. The
column is a twin pair iff no row of L(t) has u_p (eta mod p) of order 9 (on the right leg, where it passes) or 18
(on the left leg, where it passes). Each such row passes on a set of about p/4 classes per leg and is struck at 3 of
them.

**Columns with no row left (E5).** L(t) is empty iff every live row up to (27t^3 - 9t + 1)^(1/2) is in the band or
fails the quadratic layer on both legs. Such a column is a twin pair (PROVED, from 4 and 2c of session 76).
- The re-check over t <= 60 gives exactly t = 1, 2, 5, the owner's three.
- At t = 5 row 17 is in the band (17 divides x + 2 = 17), and 19, 37 and 53 fail the quadratic layer on both legs.

**Whether such columns exist above every bound: OPEN.**
- Each row p <= root asks for a failing quadratic pattern. On the column side that is a condition on p's residue
  class, fixed by the column. On the row side it is a condition on t mod p (the classes failing both legs, about 5/8
  of them).
- Building t to meet it at every live row up to R needs p in the modulus: CRT gives t of size about the product of
  the live rows to R. Its root is far above R, so the rows left return, as for the B2 carry.
- No construction found makes the quadratic layer fail at all live rows below a growing root. By Dirichlet a fixed
  pattern of characters leaves 3/8 of the live rows passing.
- Prior art: under GRH the least prime with a prescribed pair of quadratic characters is O((log t)^2), so under GRH
  such columns are finite in number.

The construction stops at step 4: the existence of columns with no row left above every bound.

## 5. The window-free form with these in hand

**(C_1), refined:** for t above every bound, every row of L(t) has u_p = eta_t mod p off the orders 9 (where it
passes on the right) and 18 (where it passes on the left). OPEN.

The cost again: at a column, the quadratic layer keeps 3/8 of the live rows and puts each kept row's 3 struck classes
per leg into its passing set of about p/4 classes. Averaged over columns, each row still blocks its 6 classes (the
fixed mean of session 76, 2b).

What an approach would need: a control over the deeper layers (u_p's l-parts for l != 3 and its exact 3-part) for the
rows of L(t), at one t, without p in a modulus.
- These layers are non-abelian (section 3), so reciprocity does not turn them into residue classes of p the way it
  turns the quadratic layer.
- The one global control of a deeper layer found is eta being a power in K. The cube is the T-orbit; any other power
  makes the legs composite.

## 6. The kernel: `LineSK38Cubic`

`C:/dev/primes/proofs/LineSK38Cubic.lean` imports `LineSK37Curve`. It has 8 theorems:
- `Tc_neg`, `Tc_S`, `S_cycle` (E1);
- `right_squares`, `left_squares` (E3);
- `right_type`, `left_type` (E2);
- `band` (E4).

Built alone with one thread: exit 0, empty log, first build. Audit (`LineSAxioms.lean`, regenerated): 524 theorems in
41 files, 0 sorryAx, 0 errors. Of the 8 new theorems, 5 use propext, Classical.choice and Quot.sound, and 3
(`Tc_neg`, `Tc_S`, `S_cycle`) use propext and Quot.sound only. Output: `work/S/session77_axioms.txt`.

## 7. The ledger of line S, sessions 50 to 77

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

FALSE AS STATED this session: none.

## 8. Where line S stands

PROVED in the kernel this session: `LineSK38Cubic` (8 theorems), E1 to E4 for every live row. The kernel holds 524
theorems in 41 files.

At one column of the cubic, four controls decide rows with no p in a modulus on t:
- silence (p mod 9);
- size;
- the band (the prime factors of t(9t^2 - 1)(9t^2 - 4));
- the quadratic layer (residue classes of p mod 12(9t^2 - 4), read from the column).

The quadratic layer decides 5/8 of the live rows at a generic column. The rows left, L(t), are decided only by the
non-abelian layers of eta_t.

The line stands at step 4: columns with no row left above every bound (OPEN; t <= 60 gives 1, 2, 5). The window-free
target stands at (C_1) refined (OPEN). The main line stands at FW(q) (OPEN).

## 9. Next test

Argument first: the deeper layers of eta_t for the rows of L(t).

Pre-register whether a column construction exists, beyond eta being a power, that fixes the Frobenius of the rows of
L(t) in K(zeta_3, eta^(1/3)) (the cube layer). Start with the rows with 9 exactly dividing p -+ 1: there order 9
needs the 3-part of eta mod p to be a generator of order 9.

Main line: (K) at q = 31 (deferred).

## 10. Prior art

- Quadratic reciprocity and the character sums of quadratic polynomials (sections 2, 3).
- Dirichlet and Chebotarev (shares of rows).
- Kummer theory and Kronecker-Weber (the abelian and non-abelian layers).
- Dickson polynomials and the algebraic factors of Lucas sequences (the unit family).
- The least prime in a character class under GRH (section 4).

