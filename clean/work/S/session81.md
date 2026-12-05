# Session 81. Line S: the exact 2-adic conductor of the 4th-power layer, and the 8th-power layer

Date: 2026-12-05. Released step 2 of 3.

## Owner's check of session 80

The owner found 0 differences.
- LineSK41Crossing was rebuilt alone: 5 theorems, all on the three axioms.
- a = 3 at odd t: 3^((N-1)/2) = -1 at all 529 prime left numbers with odd t <= 5999.
- The Pepin form on x + 1 = 4^i, i = 1..14: 0 disagreements. Prime at i = 1, 2, 3, 4 and at i = 12 (t = 5592405).
- The Lucas form on x - 1 = 2^j, j = 3..29 odd: 0 disagreements.

Owner's note, accepted: the kernel holds the left-leg row lemma and the size and primality steps. The right-leg Lucas
statement and the assembled "prime iff a witness exists" are written, not kernel.

Notation: x = 3t, D = x^2 - 4, F = Q(sqrt(-D)), and chi_4 is the quartic ring class character of F that reads
the 4th-power layer (session 79). Its field is M_4 = Q(s, sqrt(2 - x), sqrt(2 + s)) with s^2 = x + 2.

## 1. Pre-registration

What the laws in hand decide before any work:
- Session 79 decides that chi_4 is unramified at odd primes, trivial on Z_2^* and trivial on 1 + 16 O_2. With local
  class field theory, this makes the least f a function of the local extension M_4 ⊗ Q_2 over F ⊗ Q_2 alone.
- The kernel law `power_layer` decides B for every live row (b = 3).
- The argument of H2 decides C once the 8th Dickson identity is in hand.
- The 8th-power field and its group follow from Kummer theory over K(zeta_8), as in session 79.
- The binary question (step 4) is not decided by any law in hand.

Predictions for step 2, made before the class computation:
- f depends only on x mod 2^(v+5), where v = max(v_2(x - 2), v_2(x + 2)).
- Large valuations, from the local argument of section 2:
  - x - 2 = 2^v c with v >= 7: f = 1.
  - x + 2 = 2^v c with v >= 7 odd: f = 1 if c = 1 mod 4, and f = 2 if c = 3 mod 4.
  - x + 2 = 2^v c with v >= 8 even: f = 8 if c = 1 mod 4, and f = 4 if c = 3 mod 4.
- Refuted if two columns in one class mod 2^(v+5) differ, or if the computed values at v = 7, 8 differ from these.

Re-check (`work/S/session81.py`, seconds; exact, see section 2): table A at t = 2..64, and the classes with x = 2 mod 4
for v = 3..8.

## 2. The exact 2-adic conductor of chi_4 (PROVED)

**Reduction to the local extension (PROVED, written).** For f = 2^k, the forms of discriminant d_F f^2 read the ring
class group of the order Z + fO_F. The kind of u_p depends only on the class of p there if and only if chi_4 is
trivial on the local units:
- the units (Z_2 + 2^k O_2)^* = Z_2^* (1 + 2^k O_2) when k >= 1;
- all of O_2^* when k = 0.

Since chi_4 is trivial on Z_2^*, the least f is:
- 1 if chi_4 is trivial on O_2^*;
- otherwise the least 2^k with chi_4 trivial on 1 + 2^k O_2.

When 2 is inert or split in F, f = 2 cannot occur. Inert: O^*/(1 + 2O) has order 3, which is prime to the order
of chi_4. Split: O^* = 1 + 2O.

These are properties of the local norm group of M_4 ⊗ Q_2 over F ⊗ Q_2, so f is a function of that local
extension.

**Local constancy (PROVED, written).** Let v = max(v_2(x - 2), v_2(x + 2)), so v = 0 for odd x and v = 1 for
x = 0 mod 4. If x' = x mod 2^(v+5), then the local data of x and x' agree:
- a = x + 2 and a' have the same class in Q_2^*/squares, since a'/a is in 1 + 32 Z_2. The same holds for b = 2 - x.
- s' = s(1 + epsilon) with v(epsilon) >= v + 4 - v(a).
- Of 2 + s and 2 - s (product b), take the one of smaller valuation, which is <= v/2. Its relative change has
  valuation >= 4. That is above 2 + 1/e, so it lies in the squares (1 + 4 pi O is in the squares in every 2-adic
  field).

So the least f is a function of x mod 2^(v+5).

**Exact values on each class (PROVED).** Let alpha be a prime element of O_F with N(alpha) = p prime. By
reciprocity, chi_4((alpha)) = chi_2(alpha)^(-1), because chi_4 is unramified outside 2 and F is complex. Also:
- chi_2(alpha) depends only on alpha mod 16 O_F;
- (alpha) is in the kernel if and only if p splits completely in M_4, that is, z^4 - 4z^2 + 2 = x has 4 roots
  mod p.

So one prime in each residue class of (O/16O)^* reads chi_2 there exactly. The script does this with two primes per
class (they agree in every case) and takes the least f from the kernel.

Results:
- Table A, t = 2..64: **0 differences** from the owner's least f at all 63 columns.
- Coverage: these columns contain every odd class of x mod 32 and every class x = 0 mod 4 mod 64. With local
  constancy, the rules for odd x and for x = 0 mod 4 are proved for every t.
- x = 2 mod 4, x - 2 = 2^v c or x + 2 = 2^v c with v = 3..8 and c odd mod 32: two columns per class, and they agree
  in every class.

**The rule (PROVED for every t).**

| 2-adic class of x | least f |
|---|---|
| x = 1, 5 mod 8 | 4 |
| x = 3 mod 8 | 2 |
| x = 7 mod 8 | 1 |
| x = 0 mod 4 | 16 |
| x + 2 = 8c (c odd) | 4 |
| x + 2 = 2^v c, v >= 4 even | 8 if c = 1 mod 4; 4 if c = 3 mod 4 |
| x + 2 = 32c | 2 if c = 1 mod 4; 1 if c = 3 mod 4 |
| x + 2 = 2^v c, v >= 7 odd | 1 if c = 1 mod 4; 2 if c = 3 mod 4 |
| x - 2 = 8c | 4 |
| x - 2 = 16c | 2 if c = 1 mod 4; 4 if c = 3 mod 4 |
| x - 2 = 32c | 2 |
| x - 2 = 2^v c, v >= 6 | 1 |

For x = 2 mod 4, one of x - 2 and x + 2 has valuation exactly 2 and the other has valuation v >= 3; the table is
indexed by the second one.

**The large valuations by argument (v >= 7).**
- *x - 2 = 2^v c, v >= 7.*
  - a = 4(1 + 2^(v-2) c) is a square in Q_2.
  - s = 2(1 + 2^(v-3) c + ...), so 2 + s = 4(1 + 2^(v-4) c + ...) is a square.
  - So M_4 ⊗ Q_2 splits completely over F ⊗ Q_2, chi_4 is locally trivial, and f = 1.
- *x + 2 = 2^v c, v >= 7.*
  - b = 4(1 - 2^(v-2) c) is a square, so F_2 = Q_2(sqrt a) contains s, and L = F(s) splits at 2.
  - Then chi_4 on F_2^* is the quadratic symbol (., 2 + s)_(F_2). Here 2 + s = 2(1 + s/2), and 1 + s/2 is a square
    for v >= 7.
  - So chi_4(u) = (u, 2)_(F_2) = (N u, 2)_(Q_2), which is 1 iff N u = +-1 mod 8.
- With the norms of `norm_one_two_even`, `norm_one_two_odd` and `norm_one_four`:
  - v odd: F_2 = Q_2(sqrt(2c)). Every N(1 + 2y) = 1 mod 8. N(1 + sqrt(2c)) = 1 - 2c is +-1 mod 8 iff c = 1 mod 4.
    So f = 1 or 2 as in the table.
  - v even, c = 3 mod 4: F_2 = Q_2(sqrt c) is ramified. N(1 + 2 sqrt c) = 5 mod 8, while N(1 + 4y) = 1 mod 8. So
    f = 4.
  - v even, c = 1 mod 4: F_2 is split or unramified. N(1 + 4y) = 1 + 4 Tr y mod 8 with Tr onto Z_2, and N(1 + 8y)
    = 1. So f = 8.
- The computed classes at v = 7 and v = 8 agree with this.

**The datum that separates the owner's pairs.** For x = 2 mod 4, f is fixed by the side, by v, and by c mod 4, where
c is the odd part of the side with valuation v. That is x mod 2^(v+2). The owner's x mod 32 together with the two
valuations does not contain c mod 4 when v >= 4.
- t = 6: x - 2 = 16 . 1, so c = 1 mod 4 and f = 2.
- t = 38: x - 2 = 16 . 7, so c = 3 mod 4 and f = 4.
- t = 26: x + 2 = 16 . 5, so c = 1 mod 4 and f = 8.
- t = 58: x + 2 = 16 . 11, so c = 3 mod 4 and f = 4.

The same datum fixes the local field F ⊗ Q_2:
- t = 6: d_F = -20, 2 ramified.
- t = 38: d_F = -203, 2 inert.
- t = 26: d_F = -95, 2 split.
- t = 58: d_F = -1892, 2 ramified.

## 3. The 8th-power layer (PROVED)

**B, for every live row with 8 | m (kernel `power_layer`, b = 3).**
- At a right strike u_p has order 9, so its 2-part is 1 and u_p is an 8th power.
- At a left strike u_p = -w with w of order 9, so its 2-part is -1. Then u_p is an 8th power iff -1 is an 8th power
  in the cyclic G, iff 16 | m.

**C, for every live row with 8 | m (kernel `D8_unit`, `D8_comp`).**
- D_8(v + 1/v) = v^8 + v^(-8). A root z of D_8(z) = x has z = v + 1/v with v in F_p^* or in the norm-one group of
  F_(p^2).
- From v^8 = u_p or v^8 = u_p^(-1): if v lies outside G, then u_p lies in G ∩ H = {+-1}, which does not happen. So
  v is in G.
- If u_p is an 8th power, its 8 eighth roots in G give 8 distinct z: v + 1/v = w + 1/w forces w = v or w = 1/v, and
  (1/v)^8 = u_p^(-1) != u_p.
- Otherwise there is no root.
- D_8 = D_4^2 - 2, so the roots are z = +-sqrt(2 +- sqrt(2 +- sqrt(x + 2))).

**The field, the base field and the group (PROVED, written).**
- M_8, the splitting field of D_8(z) - x, lies in N_8(epsilon), where epsilon = eta^(1/8) and N_8 = K(zeta_8) =
  Q(sqrt D, i, sqrt 2).
- The base field is F_8 = N_8^rho, with rho: sqrt D -> -sqrt D, zeta_8 -> zeta_8^(-1). So F_8 = Q(sqrt 2,
  sqrt(-D)), a biquadratic CM field. Its quadratic subfields are Q(sqrt 2), F = Q(sqrt(-D)) and Q(sqrt(-2D)).
- rho extended by epsilon -> 1/epsilon commutes with the Kummer group. So M_8 F_8 / F_8 is **cyclic of order 8**.
  Hypothesis (H8): x + 2 is not in <-1, 2, D> . Q^(*2); this is equivalent to eta not being a square in N_8.
- Over Q, the group is C8 ⋊ (Z/8)^*, order 32, with Gal(F_8/Q) = (Z/8)^* acting on C8 by multiplication:
  - by -1 over Q(sqrt 2) (dihedral D8);
  - by 5 over F;
  - by 3 over Q(sqrt(-2D)).
  The 4th-power layer is the quotient C4 ⋊ (Z/4)^* = D4.
- Rows: for live rows passing E2, 8 | m iff (2/p) = 1 and 4 | m, iff p splits completely in F_8.
- The kind: u_p is an 8th power iff chi_8(P) = 1 for a prime P of F_8 above p. Here chi_8 is the octic character of
  M_8 F_8 / F_8, and chi_8^2 = chi_4 ∘ N_(F_8/F).

## 4. Does a quadratic subfield read the 8th-power layer? No (PROVED)

**Statement.** Let k be one of Q(sqrt 2), F, Q(sqrt(-2D)), or any quadratic field that meets M_8 F_8 only in Q (for
example Q(sqrt(-3D)) and Q(sqrt(-6D)) under (H8)). Let A/k be any abelian extension: any ring or ray class field of
k, hence any class group of binary forms. Then, on the live rows with 8 | m and u_p a 4th power, "u_p is an 8th power"
is not a function of the class in Gal(A/k) of the prime of k below p, even with each class joined to its inverse.

**Argument.**
- Suppose it were such a function. Let W be the abelian field of the live and E2 conditions.
- By Chebotarev, some primes split completely in A W M_8 F_8. They lie in the trivial class and are 8th powers, so
  the trivial class reads "8th power".
- Then every prime split completely in A W M_4 F_8 is an 8th power, and by Bauer, M_8 F_8 ⊂ A W M_4 F_8.
- Let G = Gal(A W M_4 F_8 / k). A W F_8 / k is abelian, so [G, G] lies in Gal(A W M_4 F_8 / A W F_8). That group
  embeds in Gal(M_4 F_8 / F_8) = C4, and [G, G] maps injectively onto the commutator subgroup of
  Gal(M_4 F_8 k / k). That commutator subgroup is (a - 1) C4, with a the action on C4:
  - order 2 for k = Q(sqrt 2), Q(sqrt(-2D)) and any k disjoint from M_8 F_8 (a = 3 mod 4 occurs);
  - order 1 for k = F (a = 5 = 1 mod 4).
- But [G, G] maps onto the commutator subgroup of Gal(M_8 F_8 k / k), which is (a - 1) C8, of order 4, 2, 4 for
  a = 3, 5, 7 (`comm_eight`):
  - order 4 for Q(sqrt 2), Q(sqrt(-2D)) and every disjoint k;
  - order 2 for F.
- In each case order 4 > 2 or order 2 > 1, a contradiction.

This is the owner's measurement D (close to half the pairs disagree in four fields at conductors up to 32), now for
every quadratic field of these kinds and every conductor.

**The object that reads the layer.** chi_8 is anticyclotomic over Q(sqrt 2): M_8 F_8 / Q(sqrt 2) is dihedral of
order 16, and the transfer to C8 is trivial. So chi_8 is a character of order 8 of the **ring class group of the
quartic CM field F_8 = Q(sqrt 2, sqrt(-(9t^2 - 4))) relative to Z[sqrt 2]**: classes of binary hermitian forms over
Z[sqrt 2], not over Z.

Its conductor:
- it is unramified at every odd prime. At l | D the ramification is already in F_8 / Q, and N_8(epsilon)/N_8 is
  unramified away from 2;
- it divides 32. chi_8 is trivial on 8th powers of local units, which contain 1 + pi^(4e+1) O, with e <= 4.

What the column fixes:
- the field F_8;
- the character, as the Artin character of F_8(sqrt(2 + sqrt(2 + sqrt(3t + 2))));
- 8 divides that ring class number;
- the relation chi_8^2 = chi_4 ∘ N.

On the rows that are 4th powers, chi_8 = +-1 is a quadratic bit read from the ideal class in F_8, not in any
quadratic field.

## 5. The joint rule with the 8th-power layer (PROVED, written)

**The 2-part rule at every 2-adic level (from `power_layer`).** At a row with v_2(m) = v, the 2-part u_2 of u_p lies
in C_(2^v).
- The right leg needs u_2 = 1. The left leg needs u_2 = -1.
- For b <= v - 1, -1 is a 2^b-th power, so the 2^b-th power layer acts on both legs together: the row is left on
  both legs or on none.
- The 2^v-th power layer names the leg: u_2 = 1 gives right, u_2 = -1 gives left, and any other u_2 is decided.

So **the 2-power layers decide a row iff u_2 is not +-1. A row with u_2 = +-1 is left on exactly one leg by every
2-power layer.**

Session 79's rules are the cases v = 1, 2. The 8th-power layer adds:
- 8 exactly dividing m, u_p a 4th power: the layer names the leg and never decides the row;
- 16 | m: both legs need u_p an 8th power, so the row is left on both legs or none.

**Shares.** The model is session 79's: a, b, c uniform; P(v) = 2^(-v); u_2 uniform in the squares when a = b = 1;
chi_t independent. Writing the c = 1 rows passing the squares as mass 1/8, the shares are:

| | after the 4th power (session 79) | after the 8th power | all 2-power layers |
|---|---|---|---|
| some leg | 55/288 = 0.1910 | (1/4 + 1/8 . 11/16) . 5/9 = 215/1152 = 0.1866 | (1/4 + 1/12) . 5/9 = 5/27 = 0.1852 |
| per leg | 5/24 = 0.2083 | (1/4 + 1/8 . 3/4) . 5/9 = 55/288 = 0.1910 | 5/27 = 0.1852 |

The last column uses the sum over v >= 2 of 2^(-(v-1)) . 2^(2-v) = 2/3. In it every row left is left on exactly one
leg.

## 6. What this adds to session 79's statement

- Session 79's rows that are never decided ("4 exactly dividing m, or 2 exactly dividing m, passing squares and cube")
  become, for every v: **a row is never decided by any 2-power layer iff u_2 = +-1.** At such a row the 2-part is
  exactly that of a strike on one named leg.
- Of the 2-power layers, binary forms over Z read the squares and the 4th power. The 8th-power layer is read by the
  ring class group of Q(sqrt 2, sqrt(-D)) over Z[sqrt 2] (section 4).
- With the 2-part settled, the decision at a row with u_2 = +-1 lies wholly in the odd part of u_p: the 3-part must
  have order exactly 9, and the l-parts for l >= 5 must be trivial.
- The construction question of session 79 becomes: a column construction under which every row up to the root with
  u_2 = +-1 that passes the squares fails the cube (session 78) or an l-layer, l >= 5. **OPEN**: no such construction
  is found. At a generic column these rows are 5/27 of the live rows up to the root.

## 7. The kernel: `LineSK42EighthLayer`

`C:/dev/primes/proofs/LineSK42EighthLayer.lean` (imports `LineSK41Crossing`) has 7 theorems:
- `D8_unit`, `D8_comp` (section 3, C);
- `comm_eight`, `comm_four` (section 4, the commutator sizes);
- `norm_one_two_even`, `norm_one_two_odd`, `norm_one_four` (section 2, the norms mod 8 at large valuations).

Built alone with one thread: exit 0, empty log, first build.

Audit (`LineSAxioms.lean` regenerated): 544 theorems in 45 files, 0 sorryAx, 0 errors. `D8_comp` uses propext and
Quot.sound only; the other 6 use the three axioms. Output: `work/S/session81_axioms.txt`.

## 8. The ledger of line S, sessions 50 to 81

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

FALSE AS STATED this session: none.

## 9. Where line S stands

PROVED in the kernel this session: `LineSK42EighthLayer` (7 theorems). The kernel holds 544 theorems in 45 files.

The 2-power layers are settled:
- the 4th-power conductor is exact for every t;
- the 8th-power layer is read by the ring class group of the quartic CM field F_8 over Z[sqrt 2], and by no quadratic
  field;
- across the whole 2-power tower, a row is undecided iff u_2 = +-1, and then it is left on exactly one leg. At a
  generic column these rows are 5/27 of the live rows up to the root.

The line stands at step 6: a column construction making every such row fail an odd layer (cube, or l >= 5) is OPEN.
The main line: FW(q), OPEN.

## 10. Next test

Released step 3: (K) at q = 31.

On line S after that: the odd part at the rows with u_2 = +-1. These are the 9th-power layer (27 | m) over
k_t . Q(zeta_9)^+ and the l = 5 layer. For each, give which rows it decides at a strike, and whether its field is
read by an object fixed by the column.

## 11. Prior art

- Local class field theory and the conductor-discriminant view of ring class characters.
- Hilbert symbols and their norm compatibility.
- Krasner's lemma (local constancy).
- Dickson polynomials.
- The holomorph C8 ⋊ (Z/8)^*.
- Bauer's theorem and Chebotarev.
- Ring class fields of CM fields (Shimura).

