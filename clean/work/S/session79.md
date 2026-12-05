# Session 79. Line S: the 4th-power layer

Date: 2026-12-05. Owner's check of session 78: 0 differences.
- LineSK39CubeLayer was rebuilt alone with 4 theorems.
- The sqrt(|D|/3) refutation was accepted: row 53 reduces to (45, 30, 53) at t = 6, and row 89 to (68, 4, 89) at t = 10.
- The bound sqrt(|D|)/2 holds at t = 3..40 (634 rows).
- The cube-class counts match at seven columns.
- 3 divides the class number of -27(9t^2 - 4) at every t = 1..120 with x not a value of T.
- The 4th-power test holds in 9,059 cases.
- The share after squares and cube is 0.204.

Note accepted: `disc_cubic` is the arithmetic of the discriminant formula with the coefficients put in.

Notation:
- x = 3t, D = x^2 - 4, s = sqrt(x + 2).
- F = Q(sqrt(-D)) = Q(sqrt(4 - x^2)).
- Live rows: p = +-1 mod 9. m = |G|; u_p = eta mod p.
- chi_t is the cubic character of session 78. c = chi(3) is the quadratic character of 3 at p.

## 1. Pre-registration

- H1 is a statement about orders in a cyclic group. The kernel (`power_layer`) decides it for every power of 2.
- H2 is the argument of G1 with D_4 in place of T, plus the identity D_4(v + 1/v) = v^4 + v^-4. It is decided.
- H3 is decided by class field theory of the imaginary quadratic field F, once the splitting field of D_4(z) - x is
  shown to be cyclic of degree 4 over F and dihedral over Q.
- The conductor: the kernel laws decide that it is a power of 2 and give an upper bound. The exact exponent as a
  function of t is not decided by any law in hand.
- The joint shares follow from Chebotarev once the layers are shown independent.
- The pre-registered question (a column construction deciding every row up to the root) is decided by no law in hand.

## 2. H1 and H2 for every live row (PROVED; kernel `power_layer`, `D4_unit`, `quartic_split`)

**The 2-part at a strike.** Model G as Z/m.
- A right strike has u_p of order 9, so its 2-part is 1, and u_p is a 2^b-th power for every b.
- A left strike has u_p of order 18, i.e. u_p = -v with v of order 9, so its 2-part is -1, the element of order 2.
  By `power_layer` with d = 18, e = 2^b: (m/18)k is a 2^b-th power iff 2^b | m/18, i.e. iff 2^(b+1) | m.
- So at a left strike u_p is a 2^b-th power exactly for 2^(b+1) | m, and not for 2^b exactly dividing m (b >= 1).
- In particular (H1): with 4 | m, u_p is a 4th power at every right strike. At a left strike it is a 4th power when
  8 | m, and a square but not a 4th power when 4 exactly divides m.

**H2.** D_4(z) = z^4 - 4z^2 + 2, and D_4(v + 1/v) = v^4 + v^-4 (`D4_unit`). Let x pass E2, so u != +-1.
- A root z = v + 1/v has v^4 = u^(+-1) with v in one of the two groups. They meet in {+-1}, so v lies in G and u is a
  4th power.
- If 4 | m and u = v^4, the four 4th roots v i^j give four distinct roots: two coinciding would force v^2 to be a 4th
  root of unity, so u = +-1.
- If 2 exactly divides m, the 4th powers of G are its squares. u = v^4 has the two solutions +-v, giving the roots
  +-(v + 1/v), which are nonzero since i is not in G.
- So: 4 roots or none when 4 | m; 2 roots or none when 2 exactly divides m. The roots are z^2 = 2 +- s
  (`quartic_split`).

## 3. H3: the field, its conductor, the three kinds

**The field (PROVED, written).** M_4 is the splitting field of z^4 - 4z^2 + 2 - x. It is Q(s, sqrt(2 - x),
sqrt(2 + s)), since sqrt(2 + s) sqrt(2 - s) = sqrt(2 - x) (`norm_two`).
- As a quartic z^4 + a z^2 + b, its group is D_4, with quadratic subfields Q(s), Q(sqrt(2 - x)) and
  Q(sqrt((x + 2)(2 - x))) = F.
- M_4 / F is cyclic of degree 4 (the base F_4 of session 78, section 4). The nontrivial element of Gal(F/Q) acts by
  inversion, so M_4 is anticyclotomic over F and lies in a ring class field of F (prior art).
- Hypothesis: M_4 has degree 8. That excludes the columns where x + 2 or 2 - x is a square, or 2 + s is a square in
  Q(s).

**The conductor is a power of 2 (PROVED, written).** Take an odd prime l.
- If l divides x + 2: l ramifies in F and in Q(s) and not in Q(sqrt(2 - x)), so L = F(s) is unramified over F at l.
  At a prime over l, s = 0 and 2 + s is a unit, so M_4 = L(sqrt(2 + s)) is unramified there.
- If l divides x - 2: l splits in Q(s) (x + 2 = 4 mod l). The prime with s = -2 mod it has v(2 + s) = v_l(2 - x).
  In L this valuation is doubled when it is odd, so it is even in every case, and the Kummer step is unramified.
- If l divides neither, nothing ramifies (the polynomial discriminant is 256(2 - x)(x + 2)^2).
- So M_4 / F is unramified at every odd prime, and the ring class conductor is 2^c.

**The upper bound c <= 4 (PROVED, written; local class field theory).**
- The character chi_4 of M_4 / F is anticyclotomic, so it is trivial on the ideles of Q, in particular on Z_2^*.
- It has order 4, so it is trivial on the 4th powers of units at 2. These contain 1 + 16 O_(F,2): in the unramified
  case by Hensel on (1 + 4v)^4, and in the ramified case because the squares of 1 + pi^k O are 1 + pi^(k+2) O for
  k >= 3.
- So chi_4 is trivial on Z_2^* (1 + 16 O_(F,2)), which is the unit group of the order of conductor 16. Hence M_4
  lies in the ring class field of conductor 16 over F: forms of discriminant 256 d_F always decide the layer.

**Against the owner's least g (discriminant -D g^2).** The 2-part of the conductor of the order of discriminant -D
depends on the column:
- x odd: -D = 3 mod 4, so the order -4D has 2-conductor 1 and g/2 is the absolute conductor.
- x = 0 mod 4: -D = 4 . (odd, = 1 mod 4), so 2g is the absolute conductor.
- x = 2 mod 4: -D = -32 r. At t = 6 and t = 10, -D = 16 d_F (d_F = -20 and -56), so 4g is the absolute conductor
  there.

| t | x | x mod 8 | least g | absolute 2-conductor | bound 16 |
|---|---|---|---|---|---|
| 3 | 9 | 1 | 8 | 4 | yes |
| 4 | 12 | 4 | 8 | 16 | yes, attained |
| 5 | 15 | 7 | 2 | 1 | yes |
| 6 | 18 | 2 | 1 | 4 | yes |
| 7 | 21 | 5 | 8 | 4 | yes |
| 8 | 24 | 0 | 8 | 16 | yes, attained |
| 9 | 27 | 3 | 4 | 2 | yes |
| 10 | 30 | 6 | 1 | 4 | yes |

All eight lie within the bound, and the bound is attained at x = 0 mod 4. The exact exponent c as a function of t is
the local conductor of chi_4 at 2, which depends on the 2-adic class of x. It is OPEN here. The pattern in the table
is consistent with c being fixed by x mod 8 for odd x.

**Which rows the layer applies to (PROVED, written).** For a live row passing E2, 4 | m iff (3/p) = 1 iff p splits in
F.
- If p = 1 mod 9, then m = p - 1, and 4 | m iff p = 1 mod 4. Since p = 1 mod 3, (3/p) = 1 iff p = 1 mod 4.
- If p = -1 mod 9, then m = p + 1, and 4 | m iff p = 3 mod 4. Since p = 2 mod 3, (3/p) = 1 iff p = 3 mod 4.
- Given E2, (-D/p) = (-1/p)(D/p) = (-1/p)(-3/p) = (3/p).

So the layer applies exactly at the rows that split in F, which are the rows represented by forms of the
discriminant. This is read from the column.

**The three kinds (PROVED, written).** For p split in F, the Frobenius in Gal(M_4/F) = Z/4 is chi_4(class of p),
defined up to inverse.
- 4th power iff p splits completely in M_4 (H2: 4 roots or none), iff chi_4 = 1.
- Square, not a 4th power: p splits in L = F(s) and not in M_4, iff chi_4 = -1.
- Non-square: chi_4 = +-i.

So the 4th powers are ker chi_4 (h/4 classes), the squares-not-4th are ker chi_4^2 minus ker chi_4 (h/4 classes),
and the non-squares are the rest (h/2 classes).
- Up to inverse, no class of order 2 is a non-square, so the non-squares give exactly h/4 classes. The owner's counts
  give h/4 at all eight columns (8, 12, 4, 2, 20, 20, 12, 4).
- The other two kinds give (h/4 + r_1)/2 and (h/4 + r_2)/2, where r_1 and r_2 count the classes of order <= 2 in each.
  The owner's numbers give r_1 = 4, 4, 4, 2, 4, 4, 2, 4 and r_2 = 4, 4, 0, 2, 4, 4, 2, 0.
- chi_4 is the Artin character of the quartic field Q(sqrt(2 + sqrt(3t + 2))), named from the column. Since chi_4 is
  onto mu_4, the ring class group has a cyclic quotient of order 4, so 4 divides its class number.

## 4. The joint rule at one column (PROVED, written; Chebotarev)

**The legs at a row passing the squares.** Let a = chi(x + 2), b = chi(2 - x), c = chi(3). The right leg passes iff
a = 1 and b = c; the left leg iff b = 1 and a = c. By 3, c = 1 iff 4 | m (for rows passing E2).
- c = 1 (4 | m): right passes iff left passes iff a = b = 1. The 4th-power layer then decides between the legs:
  - 8 | m: both legs need chi_4 = 1, so the row is left on both legs or on none.
  - 4 exactly dividing m: the right leg needs chi_4 = 1 and the left needs chi_4 = -1. Since u_p is a square,
    chi_4 = +-1, so **the row is left on exactly one leg, always.** The layer chooses the leg and never decides the row.
- c = -1 (2 exactly dividing m): the legs are exclusive (right a = 1, b = -1; left a = -1, b = 1), and the 4th-power
  layer does not apply.

**Shares of the live rows up to the root.** a, b and c are independent and uniform. 8 | m and 4 exactly dividing m
split the c = 1 rows evenly. chi_4 is uniform on +-1 over the rows split in L. chi_t is independent of all of these:
its field meets the 2-power fields only in abelian fields that the conditions already account for.

| | before the 4th power | after |
|---|---|---|
| some leg | 3/8 . 5/9 = 5/24 = 0.2083 (owner 0.2072) | (1/4 + 1/8 . 3/4) . 5/9 = 11/32 . 5/9 = 55/288 = 0.1910 (owner 0.1906) |
| per leg | 1/2 . 5/9 = 5/18 = 0.2778 (owner 0.2746) | (1/4 + 1/8) . 5/9 = 3/8 . 5/9 = 5/24 = 0.2083 (owner 0.2071) |

The 4th-power layer removes 1/12 of the rows on some leg (11/12 kept) and 1/4 of the per-leg strike chances (3/4
kept).

**Rows left, as a statement about t.** L_4(t) is the set of live rows p up to the root, outside the band, with:
1. the squares passing on a leg;
2. the cube condition: chi_t(p) != 1 if 9 exactly divides m, chi_t(p) = 1 if 27 | m;
3. if 8 | m: chi_4(p) = 1;
4. if 4 exactly divides m: always, with the leg named by chi_4(p) (right if 1, left if -1).

Each condition reads the row's class mod 216 (from p mod 8 and mod 27) and its classes in the two form class groups,
both fixed by the column. Example t = 17: row 37 has 4 exactly dividing m and chi_4 = -1, so it is left on the left
leg only, and it strikes the left leg (132497 = 37 . 3581).

## 5. The pre-registered question

**Does a column construction other than eta being a power make the two binary layers decide every row up to the
root? No construction is found. OPEN.**

Exactly which rows the binary layers can never decide (PROVED, from 4):
- a row with 4 exactly dividing m that passes the squares and the cube is left on one leg at every column;
- a row with 2 exactly dividing m that passes the squares and the cube is left on its one leg.

So for the binary layers to decide every row up to the root, every such row would have to fail the squares or the
cube. That is the session 78 question again, on the rows with 8 not dividing m, which are 3/4 of the live rows.

The constructions in hand:
- eta a cube (x = T(y0)) makes chi_t trivial. The 9-exactly rows become silent, but the 27 | m rows then all pass
  the cube and are left.
- eta a square (x = D_2(y) = y^2 - 2, i.e. x + 2 a square) makes every row pass the first square. That adds rows.
- eta a 4th power (x = D_4(y)): by session 77 the right leg factors, so the column is not a twin pair.

What is known of the rows left from the column: their classes mod 216 and in C(-27(9t^2 - 4)) and the ring class
group of conductor dividing 16 over F. What is not known from binary forms: the 8th-power layer (8 | m), the 9th-power
layer (27 | m) and the odd l >= 5 layers. These are read by ideal classes of fields of degree >= 4 (session 78).

Prior art: under GRH the least prime in a Chebotarev class of the compositum is O((log t)^2). So under GRH the columns
where L_4(t) is empty are finite in number; the owner finds 1, 2, 5, 11 for t <= 400.

## 6. The window-free form with this in hand

(C_1), refined: for t above every bound, every row of L_4(t) has eta_t mod p off the orders 9 and 18. OPEN.

Every control that binary quadratic forms can read is now in hand: n = 2 (residue classes), n = 3 (forms of
discriminant -27(9t^2 - 4)) and n = 4 (the ring class group of conductor 2^c <= 16 over Q(sqrt(-(9t^2 - 4)))). They
leave 55/288 of the live rows up to the root at a generic column, and the mean blocking per row stays fixed.

What an approach would need:
- a control of the non-binary layers (8th powers, 9th powers, l >= 5) on L_4(t), i.e. ideal classes of the fields
  K(zeta_n)^rho of degree phi(n) >= 4; or
- a column construction that places the Frobenius of every row up to the root in a deciding class of the compositum,
  without eta being a power.

## 7. The kernel: `LineSK40FourthLayer`

`C:/dev/primes/proofs/LineSK40FourthLayer.lean` imports `LineSK39CubeLayer`. It has 4 theorems: `D4_unit`,
`quartic_split`, `norm_two`, `power_layer`.
- Built alone with one thread: exit 0, empty log, first build.
- Audit (`LineSAxioms.lean`, regenerated): 532 theorems in 43 files, 0 sorryAx, 0 errors. The first audit run returned
  empty output; the audit file then ran clean directly, and the rerun printed all 532.
- Of the 4 new theorems, 1 (`D4_unit`) uses the three axioms and 3 use propext and Quot.sound only.
- Output: `work/S/session79_axioms.txt`.

## 8. The ledger of line S, sessions 50 to 79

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

FALSE AS STATED this session: none.

## 9. Where line S stands

PROVED in the kernel this session: `LineSK40FourthLayer` (4 theorems). The kernel holds 532 theorems in 43 files.

The binary layers are complete:
- squares (residue classes of p);
- cube (forms of discriminant -27(9t^2 - 4));
- 4th power (the ring class group of conductor 2^c <= 16 over Q(sqrt(-(9t^2 - 4)))).

They leave 55/288 of the live rows up to the root at a generic column. The rows with 8 not dividing m that pass the
squares and the cube are never decided by them.

The line stands at step 5: no column construction, other than eta a power, is found that makes the binary layers
decide every row up to the root (OPEN). The exact 2-adic conductor exponent is OPEN. (C_1) is OPEN. The main line
stands at FW(q) (OPEN).

## 10. Next test

Argument first: the 2-adic conductor exponent c of chi_4 as a function of x mod 2^k, from the local field
Q_2(sqrt(-D), s, sqrt(2 + s)), checked against the eight least g of H3.

Then the first non-binary layer: the 8th-power layer at rows with 8 | m. Its base field is K(zeta_8)^rho of degree 4,
containing Q(sqrt 2). Say what it decides at a strike (right: always passed; left: passed iff 16 | m) and whether
its Frobenius at a live row reduces to a binary condition over a quadratic subfield.

Main line: (K) at q = 31 (deferred).

## 11. Prior art

- Dickson polynomials (H2).
- Quartics z^4 + a z^2 + b with group D_4.
- Ring class fields of imaginary quadratic fields; local class field theory and Hensel (the conductor bound).
- Chebotarev (shares).
- The least prime in a Chebotarev class under GRH.

