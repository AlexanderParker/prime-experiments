# Session 108, line S: the basin of a twin gear, the Dickson tooth law in the kernel, and the cover question

Parent: session 107 (the successor map on twin bases, K68). Spawned by its open statement and its two open items: the
kernel form of the Dickson tooth law, and the set of bases one twin gear collects.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

Open statement (from session 107). Every twin base n has a twin base n' > n with 3 | n' and 6n in D_r(H_eps) modulo
q = 6n' + eps; equivalently q | T^(v_3(n')+1)(6n)^2 - 4.

## 1. Pre-registration (written before any computation)

Coordinates. q = 6n' + eps prime, q >= 5, eps = +-1, n' = 3^a r with 3 not dividing r, N = 6n' = q - eps =
2 * 3^(a+1) * r. K is the algebraic closure of ZMod q. For an integer y, s_y in K is a root of s^2 - y s + 1
(s_y + 1/s_y = y). The eps-half: y is in H_eps when q | y^2 - 4, or eps = 1 and y^2 - 4 is a square mod q, or eps = -1
and y^2 - 4 is a non-square mod q. D_r = lucV(., r). The basin of the gear q: the residues X whose orbit under T
reaches +-2 modulo q (teeth, +-1, +-2). The neighbors of the base pair 6n -+ 1 are L = 6n - 2 and R = 6n + 2.

Theory.
(a) Half lemma. y is in H_eps iff s_y^N = 1: the eps-half is the trace image of the torus of order N (the split torus
F_q* for eps = 1, the norm-one torus for eps = -1). Both gears of one twin pair n' have the same torus order N = 6n'
(6n' + 1 - 1 = 6n' - 1 + 1); they differ only in the half. The pair's two basins are one object, the r-th power image
of the torus of order 6n', read in the two halves.
(b) Dickson tooth law. X is in the basin of q iff X = D_r(y) mod q for some y in H_eps. Proof: if X is in the basin,
its root u has u^(2 * 3^(a+1)) = 1 (level cap and the order law); an r-th root s of u in K has s^N = u^(2 * 3^(a+1))
= 1, so y = s + 1/s is fixed by Frobenius, lies in ZMod q, lies in H_eps by (a), and D_r(y) = u + 1/u = X. Conversely
s^N = 1 gives u = s^r with u^(2 * 3^(a+1)) = 1, so T^(a+1)(X) = +-2 and the basin law (K68) gives a row or X = +-2.
(c) Cofactor form. For X not +-1, +-2 mod q: X is a row of some level iff u^(2 * 3^(a+1)) = 1 (K61 `gate_iff_pow`
with e = a + 1, since v_3(q^2 - 1) = a + 1).
(d) Mirror-neighbor law. Every basin point X has X in H_eps (the half: (L R | q) = eps for X = 6n, since
X^2 - 4 = L R). For r even, D_r(y) = D_2(z) = z^2 - 2 with z = D_(r/2)(y) in H_eps, so R = X + 2 = z^2 is a square mod
q and L = X - 2 = z^2 - 4 has character eps. For r = 2 the two conditions are also sufficient: the gear of a base
n' = 2 * 3^a collects exactly the bases with (R | q) = 1 and (L | q) = eps (or a zero). For r = 1 the half alone.
(e) The cover question. The basin of q is the r-th power class of the torus of order 6n'. Its quadratic part is read
on the mirror neighbors L, R of the base pair; its odd part (primes l >= 5 dividing r) is the l-th power class of
u_n = 3n + sqrt(9n^2 - 1) in the torus. The gears with r = 1 (n' = 3^a, pairs 2 * 3^(a+1) -+ 1) and r = 2
(n' = 2 * 3^a, pairs 4 * 3^(a+1) -+ 1) collect by characters alone; they lie on the sparse sequences c * 3^b -+ 1.
Expected status: OPEN (cover for every base), with the exact object: the r-th power class of u_n at each twin gear
above 6n + 2; the construction fixes it at no gear above 6n + 2 other than the divisors of n's own legs.

What the kernel already decides (read first).
- (a): K61 `split_iff_square` (u^q = u iff X^2 - 4 square, for q not dividing X^2 - 4) and K59 `frob_root`
  (u^q = u or u^q = 1/u) give the two cases; the statement "H_eps iff s^N = 1" is not stated.
- (b): not stated. Parts: K58 `order_law_N(')`, `lucV_field`, `root_exists`; K59 `pair_gate_column`; K68 `basin_two`,
  `basin_neg_two`. The Frobenius-fixed elements of K being ZMod q is not stated.
- (c): decided by K61 `gate_iff_pow` once v_3(q^2 - 1) = a + 1 is supplied (K59 `pair_depth` gives the 3-part of the
  pair); the packaged form is not stated.
- (d): the half for rows at levels k >= 0 with q not dividing X^2 - 4 is K61 `gate_character`; the neighbor form and
  the r even and r = 2 statements are not stated.
- (e): not stated.

Predictions.
- P1 the kernel holds (b) for both eps = 1 and eps = -1 this session.
- P2 on the session 107 edges (n <= 300, q <= 10^6, 105 edges): r even gives (R | q) = 1 and (L | q) = eps; r odd gives
  (L R | q) = eps: 0 exceptions.
- P3 at every pair (n, q) with n <= 300 a twin base, q in (6n + 2, 10^6] a twin member with r = 2: edge iff
  (R | q) = 1 and (L | q) = eps: 0 mismatches.
- P4 twin pairs 2 * 3^b -+ 1 with b in 2..500 (r = 1, a = b - 1 >= 1): exactly one, (17, 19).
- P5 twin pairs 4 * 3^b -+ 1 with b in 2..500 (r = 2, a = b - 1 >= 1): between 1 and 3 ((107, 109) at b = 3 among them).
- P6 the 10 bases without an edge: among their candidate gears (3 | n', half eps), the share failing at the mirror
  neighbors (r even and (R | q) = -1) is between 0.20 and 0.30.
- P7 the twin pairs with both members <= 3000 and a >= 1: the two basins have the same size 3^(a+1) + 1: 0 exceptions.

Refutation. P1: a case not closed is reported with exactly what it needs. P2, P3, P7: an exception refutes the law or
the script. P4, P5, P6 outside their ranges: FALSE AS STATED with instance, counterpoint, adjudication.

Next child, fixed in advance. If (d) holds: the odd part of r, the l-th power class of u_n for l >= 5, built in its
own coordinate (the gears with r = l a prime), before any interaction with the 2-part.

Addendum (written after P2-P7 and the check `session108b.py` of the r = 2 pair 4 * 3^15 -+ 1, before computing
P8-P10). Theory (f): along one family of gears n' = c * 3^a with c in {1, 2} fixed (pairs 2c * 3^b -+ 1,
b = a + 1), the edge condition of a base n is a pair of characters of the neighbors R = 2(3n + 1) and L = 2(3n - 1) at
q. By Jacobi reciprocity (q odd, q = 2c * 3^b -+ 1 fixed mod 8) these characters depend on q modulo the odd parts of
3n + 1 and 3n - 1 only, that is on 3^b modulo them. So the set of b at which the family's pair collects n (when both
members are prime) is a union of classes G(n) of b modulo P(n) = lcm(ord_{m+}(3), ord_{m-}(3)), m-+ the odd parts of
3n -+ 1: the base has teeth along the family's exponent. Read with Jacobi symbols for every b, prime or not.
- P8 for c = 2, the pattern of b in {2, ..., 2 P(n) + 1} repeats with period P(n) at all 55 bases: 0 exceptions.
- P9 G(n) is nonempty at at least 50 of the 55 bases (c = 2), with mean density |G(n)| / P(n) between 0.35 and 0.55.
- P10 the bases 103, 170, 172 (no edge found yet): G(n) nonempty for c = 2 at each.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | both eps in the kernel | both, `dickson_teeth` | holds |
| P2 | 0 exceptions | 0 of 105 edges | holds (K69 `tooth_half`, `even_gear`) |
| P3 | 0 mismatches | 0 of 16 pairs (r = 2); r = 1: 0 of 4 | holds (K69 `two_gear`) |
| P4 | exactly (17, 19) | exactly (17, 19) | holds |
| P5 | 1 to 3 pairs | 2: (107, 109) at b = 3, (57395627, 57395629) at b = 15 | holds |
| P6 | 0.20-0.30 | 6903 / 27071 = 0.255 | holds |
| P7 | 0 exceptions | 0 of 24 pairs | holds |
| P8 | period P(n), 0 exceptions | reduced form = direct Jacobi 0 of 6545; direct period 0 of 10 | holds |
| P9 | nonempty >= 50; density 0.35-0.55 | nonempty 51; density 0.288 | first part holds; density FALSE AS STATED |
| P10 | nonempty at 103, 170, 172 | 12 / 60, 266 / 1524, 2463 / 7820 | holds |

## 2. Setup

Kernel file `proofs/LineSK69Basin.lean` (imports LineSK68Succ). Scripts: `session108.py` (P2-P7, twin members
q <= 10^6, 55 twin bases n <= 300), `session108b.py` (the r = 2 pair 4 * 3^15 -+ 1 against the direct orbit),
`session108c.py` (P8-P10: the families c = 2 and c = 1 read with Jacobi symbols; the reduced form from Jacobi
reciprocity checked against the direct symbol for b = 2..120, periodicity checked directly where P(n) <= 60, G(n)
taken over one period from the reduced form). Outputs `session108_out.txt`, `session108b_out.txt`,
`session108c_out.txt`.

## 3. Results

The kernel. The Dickson tooth law holds for both halves: X is in the basin of the twin gear q = 6n' + eps iff
X = D_r(y) mod q for some y in the eps-half (`dickson_teeth`). The proof builds the torus of order N = q - eps inside
the algebraic closure of ZMod q: the half is the trace image of the torus (`half_torus`), and an element fixed by
z -> z^q comes from ZMod q (`frob_fixed`, by counting the q + 1 roots of X^q - X that a non-fixed element would add).

The neighbor law on the edges. At all 105 edges of session 107: for r even, R = 6n + 2 is a square mod q and
L = 6n - 2 has the character eps; for r odd, L R has the character eps. 0 exceptions.

The small-r gears. At r = 2 (16 pairs (base, gear) with q <= 10^6) the edge is exactly "(R | q) = 1 and
(L | q) = eps"; at r = 1 (4 pairs) exactly "(L R | q) = eps". 0 mismatches. Twin pairs 2 * 3^b -+ 1, b = 2..500: only
(17, 19). Twin pairs 4 * 3^b -+ 1, b = 2..500: (107, 109) and (57395627, 57395629) (b = 15, n' = 2 * 3^14 = 9565938,
a = 14).

One gear pair collects 21 of the 55 bases. By `two_gear` the pair 4 * 3^15 -+ 1 collects every base n with
6n + 2 < 57395627 whose neighbors have the right characters, at levels up to 14. Among the 55 bases n <= 300 it
collects 21 (direct orbit against the characters: 0 mismatches of 110), among them six of the ten bases without an
edge below 10^6: 30, 100, 137, 143, 242, 247 (levels 11 to 14). Of the ten, 103, 170 and 172 stay without a found edge,
and 33 has the level-2 hit above 10^6 of session 106.

The pair as one object. For the 24 twin pairs with both members <= 3000 and a >= 1 the two members' basins have the
same size 3^(a+1) + 1 (0 exceptions): both are the r-th power image of a torus of order 6n', one split, one norm-one.

The teeth of a base along a family. Along the gears n' = 2 * 3^a (pairs 4 * 3^b -+ 1), whether the pair at b collects
the base n is a function of b modulo P(n) = lcm(ord_{m+}(3), ord_{m-}(3)), m-+ the odd parts of 3n -+ 1 (reduced form
equal to the direct Jacobi symbol at all 6545 (base, b) with b <= 120; direct periodicity at the 10 bases with
P(n) <= 60, 0 exceptions). The set G(n) of good classes is nonempty at 51 of 55 bases, mean density 0.288, maximum
0.5. It is empty at exactly n = 1, 5, 33, 40: the twin bases n <= 300 with 3n + 1 a perfect square (4, 16, 100, 121).
For 103, 170, 172 the good classes exist: 12 of 60, 266 of 1524, 2463 of 7820 (least b: 3, 9, 4).

The bases without an edge (P6). Of their 27071 candidate gears (3 | n' and the half), 6903 (0.255) fail at the
neighbors (r even and R a non-square mod q); among the r-even candidates R is a square at 0.502.

## 4. Mechanism

The basin of a twin gear is one object: the r-th power image of a torus. The gear q = 6n' + eps carries the torus of
order N = 6n' = q - eps: the multiplicative group of ZMod q for eps = 1, the norm-one elements of the quadratic
extension for eps = -1. T acts on it as s -> s^3, and the trace s + 1/s carries it onto the eps-half. The orbit of X
reaches +-2 iff its root has order dividing 2 * 3^(a+1) (`basin_pow`, `pow_basin`), iff the root is an r-th power in
the torus, iff X = D_r(y) with y in the half (`dickson_teeth`). The two gears of one twin pair have the same order
6n' and the same r and a: their basins are the same image in the split and the norm-one torus, of the same size
3^(a+1) + 1, in opposite halves. That is the pair's basin as one mirrored object.

The basin is read on the mirror neighbors of the base pair. For X = 6n, X^2 - 4 = L R with L = 6n - 2, R = 6n + 2, the
two numbers flanking the base pair 6n -+ 1. Every basin point lies in the half: (L R | q) = eps (`tooth_half`). For r
even the basin point is D_2 of a half point z: R = X + 2 = z^2, so R is a square, and L = z^2 - 4 has the character eps
(`even_gear`). For r = 2 these two characters are the whole condition (`two_gear`); for r = 1 the half alone. Deeper
powers of 2 in r iterate square roots of R; an odd prime l >= 5 in r asks for the l-th power class of the root
u_n = 3n + sqrt(9n^2 - 1) in the torus.

The construction blocks some bases from whole families. When r = 2 (mod 4), q = 6n' + eps = 3 or 5 (mod 8), so 2 is a
non-square mod q. If 3n + 1 = w^2, then R = 2w^2 is a non-square, and the base is in the basin of no such gear
(`square_block`). 3n - 1 is never a square (it is 2 mod 3), so the block falls on the right neighbor only. On the data
the family r = 2 leaves exactly these bases without a good class (n = 1, 5, 33, 40).

Along a family the base has teeth in the exponent. Fix the shape of n' (n' = 2 * 3^a). For the pair 4 * 3^b -+ 1 the
two conditions are Jacobi symbols of R and L at q; Jacobi reciprocity turns them into symbols of q modulo the odd parts
of 3n + 1 and 3n - 1, and q mod m is 4 * 3^b -+ 1 mod m. So the conditions depend on b through 3^b modulo m+ and m-:
the base n has a fixed set of good classes G(n) of b modulo P(n). A pair of the family collects n exactly when its b is
in G(n) and both 4 * 3^b - 1 and 4 * 3^b + 1 are prime.

The cover question. A base is collected by some twin gear above any bound iff one of the families (any shape of n')
has a twin pair at an exponent in that base's good classes. For the r = 2 family: the good classes of n are fixed
by the construction (nonempty unless 3n + 1 is a square), and what is left is the twin property of 4 * 3^b -+ 1 at
those b. The object that leaves a base uncovered is, per family, the absence of a twin pair of that family in the base's
good classes. That is the twin question on the sequence 4 * 3^b -+ 1 restricted to classes of b; for general r it is the
twin question on 2r * 3^b -+ 1 with the r-th power class of u_n in place of the two characters.

Prior art, one line each. Dickson polynomial value sets over finite fields (Chou, Gomez-Calderon, Mullen 1988); the
supplement (2 | p) = 1 iff p = +-1 (mod 8) and Jacobi reciprocity (Gauss, Jacobi); primes of the form k * 3^b -+ 1
(Proth-type sequences, Riesel 1956 for k * 2^n - 1).

## 5. Laws

Kernel file `proofs/LineSK69Basin.lean` (imports LineSK68Succ; definition `halfIn` and 14 theorems). Audit
`session108_axioms.txt`: 933 theorems in 72 files, 0 sorryAx. Of the new 14, twelve rest on propext, Classical.choice
and Quot.sound, and `lucV_sq`, `gear_torus` on propext only.

- L69.1 `frob_fixed` PROVED. z in the algebraic closure of ZMod q with z^q = z is the image of some c in ZMod q.
- L69.2 `trace_two_iff`, `half_torus` PROVED. For s + 1/s = y: q | y^2 - 4 iff s^2 = 1. For N even with N = q - eps:
  halfIn q eps y iff s^N = 1.
- L69.3 `basin_pow`, `pow_basin` PROVED. For q = 6n' + eps, n' = 3^a r, 3 not dividing r: X in the basin implies
  u^(2 * 3^(a+1)) = 1; u^(2 * 3^b) = 1 implies X in the basin.
- L69.4 `gear_torus`, `dickson_teeth` PROVED. The Dickson tooth law, both halves: X in the basin iff
  q | D_r(y) - X for some y with halfIn q eps y.
- L69.5 `tooth_half` PROVED. Every basin point is in the eps-half.
- L69.6 `lucV_sq`, `even_gear`, `two_gear` PROVED. D_2(z) = z^2 - 2. For r = 2 r2: a basin point X has
  q | z^2 - (X + 2) with z in the eps-half. For n' = 2 * 3^a: X in the basin iff such a z exists.
- L69.7 `square_block` PROVED. For n' = 3^a * 2(2 r2 + 1) with 3 not dividing r, X + 2 = 2w^2, q not dividing w: X is
  not in the basin.
- L69.8 `gear_three`, `edge_order` PROVED. 3^(a+2) does not divide q^2 - 1; a residue other than +-1, +-2 is a row of a
  level k >= 1 iff u^(2 * 3^(a+1)) = 1 (cofactor 1), through K61 `gate_iff_pow`.
- L69.9 the family teeth. MEASURED (reduced form = direct Jacobi at 6545 (base, b), 0 mismatches; direct periodicity 10
  of 10): along the gears n' = 2 * 3^a the collecting condition of a base n depends on b modulo P(n). Written proof
  by Jacobi reciprocity; the kernel form OPEN (next test: Mathlib `jacobiSym` reciprocity and the supplement for 2,
  applied to 4 * 3^b -+ 1).
- L69.10 the block set. MEASURED (55 of 55 bases n <= 300): the family n' = 2 * 3^a has no good class for the base n
  iff 3n + 1 is a square. The direction "3n + 1 a square gives no edge" is PROVED (`square_block`); the converse OPEN
  (next test: for 3n + 1 not a square, a class of b with (R | q+) = (L | q+) = 1 or (R | q-) = 1, (L | q-) = -1, built
  from a prime of odd exponent in 3n + 1 and the order of 3 modulo it).

## 6. Counterpoints and adjudications

- P9 density. Statement: the mean density of G(n) along the family c = 2 is between 0.35 and 0.55. Instance: 0.288.
  Counterpoint: the prediction counted each of the two pair members as a quarter-chance with independent characters
  (7/16); the family fixes (2 | q) = -1 at both members, so R's character is the negative of its odd part's, and four
  bases have density 0 by `square_block`; the remaining classes are not uniform over the period. Adjudication: FALSE
  AS STATED for the density range; the structural statement (nonempty exactly off the squares 3n + 1) stands as
  measured, half of it proved.
- Periodicity for c = 1. Statement (read off the same script for the family 2 * 3^b -+ 1): the pattern repeats with
  P(n). Instance: 1 exception of 10. Counterpoint: for c = 1, q = 2 * 3^b -+ 1 changes class mod 8 with the parity of
  b, so (2 | q) alternates and the period is lcm(2, P(n)); the reduced form, which reads q mod 8, agrees with the direct
  symbol at every b (0 mismatches). Adjudication: the period of the c = 1 family is lcm(2, P(n)); the c = 2 statement
  (P8) is unaffected, since 4 * 3^b is 4 mod 8 for every b.
- "The ten bases have no successor." Counterpoint: six of them are collected by one r = 2 pair at 5.7 * 10^7, and
  103, 170, 172 have good classes in the same family. Adjudication: the list is a range statement; the gear that
  collects them is fixed by its shape and its exponent class, not by a window.

## 7. Where the line stands

The basin of a twin gear is built and in the kernel: the r-th power image of the torus of order 6n', read on the
eps-half (`dickson_teeth`), with the pair's two gears as the same image in the split and the norm-one torus. Its
quadratic layer is read on the mirror neighbors L = 6n - 2 and R = 6n + 2 of the base pair, and for r = 2 it is
exactly two characters (`two_gear`). The construction blocks the bases with 3n + 1 a square from every gear with
r = 2 (mod 4) (`square_block`). Along a family of gears of one shape, each base has a fixed set of good exponent
classes (Jacobi reciprocity; measured).

Open items.
- OPEN: every twin base n has a twin base n' > n with 6n in the basin of 6n' + eps. Per family of shape r, this is a
  twin pair 2r * 3^b -+ 1 at an exponent b in the base's good classes; for r = 2 the classes are G(n) mod P(n), fixed
  by 3^b modulo the odd parts of 3n -+ 1. Next test: the union over shapes r = 2^j (iterated square roots of R) of the
  good classes, and whether the families of different shapes leave any base with no class at all, starting with the
  bases 3n + 1 = w^2 that r = 2 (mod 4) blocks (do the shapes r = 0 (mod 4) or odd r collect them by construction?).
- OPEN: the kernel form of the family teeth (L69.9) and the converse of the block (L69.10).
- Measurement only: the density of G(n) (mean 0.288 for c = 2) and the share 0.255 of candidates failing at the
  neighbors.
