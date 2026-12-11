# Session 99, line S: the triangle carried to every level as a transfer law between bases

Parent: session 98 (the gate tree of a prime, the pair form F_k(n, m), the level pair, the level-1 triangle; K59).
Spawned by session 98's proposed next test: the level-1 triangle ties three columns (n, m, n + m) through one
integer. This session asks whether that tie is the level-1 face of a transfer law that works at every level, carries
a base's level rows to other bases, and makes the tree of a prime one orbit of one origin; and then which tied pair
a twin base is carried to by construction.

## 1. Pre-registration (written before any computation)

Coordinates as in session 98. T(x) = x^3 - 3x; X = 6n; N_k = T^k(X) - 1, N'_k = T^k(X) + 1; level pair
m_k = T^k(6n)/6. Chebyshev map C_a: C_0 = 2, C_1 = x, C_(a+1) = x C_a - C_(a-1); it is K58's Lucas sequence,
C_a(x) = `lucV x a`, so C_a(u + 1/u) = u^a + u^(-a) (`lucV_field`) and C_3 = T (`level_lucas` at k = 1). A spine of
r: a class s of layer e(r), side N (ord u = 2 * 3^e). Pair form F_k, G_k as in session 98.

Record of the peer's recount (session 98): the 63 both-leg holds below the base count every pair whose two members
are both level rows of the base, at any levels and sides ("both-leg hold, any form"). The strict C1 form, the same
level on opposite sides (36m^2 - 1 divides F_k or G_k), counts 28 of them ("both-leg hold, C1 form"). Both names are
kept from here on.

### Part A: the transfer law at every level (kernel)

A1 (composition). C_a(C_b(x)) = C_(ab)(x) for all integers x, a, b >= 0; hence C_a(T(x)) = T(C_a(x)) and
C_a(T^k(x)) = T^k(C_a(x)). Decided by K52..K59? No: K58 has `lucV_triple` (b = 3 on one side only) and the field
form, not the composition. Proof route: a root u of z^2 - xz + 1 in the complex numbers, then `lucV_field` twice and
injectivity of the integers in the complex numbers. Prediction: PROVED (kernel).

A2 (fixed points). C_a(1) = 1 when a = +-1 mod 6, and C_a(-1) = -1 when 3 does not divide a. Mechanism: C_m(1) has
period 6 (u a primitive 6th root), C_m(-1) period 3. Prediction: PROVED (kernel), from C_(m+3)(1) = -C_m(1) and
C_(m+3)(-1) = C_m(-1).

A3 (difference divisibility). x - z divides C_a(x) - C_a(z) for all integers; and x divides C_a(x) for odd a. With A1
and A2: T^k(x) - 1 divides T^k(C_a x) - 1 and T^k(x) + 1 divides T^k(C_a x) + 1 (gcd(a, 6) = 1); and 6 | C_a(6n).
So with n_a = C_a(6n)/6: every level-k row of base n is a level-k row of base n_a, on the same side (the transfer
law). Decided? No. Prediction: PROVED (kernel). The peer's G1 is confirmed by this.

A4 (the converse, on tree classes only). If q is a level row of n (ord u = c * 3^(k+1)) and gcd(a, 6) = 1, then
gcd(a, ord u) = 1 and some C_a' undoes C_a on the class: C_a'(C_a(6n)) = 6n mod q. Prediction: PROVED (kernel, field
form, via `exists_pow_eq_self_of_coprime`). The bare converse "q a level row of n_a forces q a level row of n" is
predicted FALSE AS STATED: when ord u_n has a prime factor p >= 5 and p | a, u_n^a can land in the tree while u_n is
off it. Refuted (the prediction of falsity) if no instance exists among n <= 40, q < 400, a in {5, 7, 11, 13}.

A5 (the tower form). With T^k(6n) = 6 m_k (K54 `level_six`): for q | 6M - 1, q | N_(k+1)(6n) iff
q | F_1(m_k, M), and q | N'_(k+1)(6n) iff q | G_1(m_k, M); for q | 6M + 1 the sides swap. With K59's `triangle_one`
the level-1 triangle therefore acts at every level on the columns (m_k, M, m_k + M). Decided: yes, by K59
`pair_form_lower`/`_upper` at k = 1 applied to the base m_k, plus K54 `level_six`; the kernel statement is a
two-line corollary. Prediction: PROVED (kernel).

### Part B: the tree as one orbit

B1 (layer shift, forward). In any monoid: ord u = c * 3^(i+j) and b = 3^i d with d prime to 3c gives
ord u^b = c * 3^j (side kept, layer moved down by i); ord u = 2 * 3^(i+j) and b = 3^i * 2 * d' with d' prime to 3
gives ord u^b = 3^j (side N to side N'). Prediction: PROVED (kernel).

B2 (one orbit). In a field, if w has order N > 0 and u^N = 1, then u = w^b for some b < N; so with s a spine
(w + 1/w = s, N = 2 * 3^e) every class of the tree is C_b(s). Prediction: PROVED (kernel, through
`IsPrimitiveRoot.eq_pow_of_pow_eq_one`). Check (the peer's G2): for the primes 5 <= r < 1500 with e >= 2, the gate
classes equal {C_b(s) : b mod 2 * 3^e, v3(b) <= e - 2}, and C_b with gcd(b, 6) = 1 permutes each layer keeping the
side; 0 exceptions predicted.

B3 (the gate condition as an offset). r is a gate of n iff 6n = C_b(s_r) mod r for some b with v3(b) <= e - 2; the
level is e - 1 - v3(b) and the side is N iff b is odd. Written from B1 and B2 and K58.

B4 (the two spines of a twin pair). In the pair coordinate y = n/m the lower member's tree is the root set of
T^(j-1)(y) -+ 1 mod 6m - 1 and the upper member's the root set of the same polynomials mod 6m + 1 (session 98, C1);
a spine of the upper member in the base coordinate is minus a side-N' class in y. Prediction: no relation between the
two spines beyond this shared polynomial (the residues mod 6m - 1 and mod 6m + 1 are independent; CRT). WRITTEN.

### Part C: the converging step

The maps from a base n: the transfer n -> n_a = C_a(6n)/6 (gcd(a, 6) = 1), the tower shift n -> m_k, and the
triangle on the tower (columns m_(k-1), M, m_(k-1) + M).

C1 (which pairs the maps tie to n, and what they hold). Predictions:
- the level pair m_k holds both legs of n at level k (session 98);
- the transferred level pair m_k(n_a) = C_a(6 m_k)/6 has members C_a(T_k) -+ 1, multiples of N_k and N'_k (A3 at
  level k), so for a > 1 its members are composite multiples of n's own level numbers;
- the triangle columns m_(k-1) + m_k and n + m_1 hold n only through primes of N_k N'_k that also divide
  6(m_(k-1) + m_k) -+ 1; predicted to hold no leg of n in the measured range except by coincidence.
So the maps carry n to pairs whose members are n's level numbers or their multiples; the tied pairs above R are the
level pairs themselves.
C2 (measure). On the 314 twin bases n <= 3000 and the twin pairs with 6M + 1 < 200000: the 259 one-leg holds of
session 98 fall on a tied column (m_k, m_(k-1) + m_k, n + m_1, C_a(6 m_k)/6 for a in {5, 7, 11, 13}) only at bases
n <= 9 (the tied columns exceed 33333 for n >= 10). Prediction: exactly 1 hold on a tied column (base 1, pair 33).
Refuted if more than 3.
C3 (what the holds are). Every one-leg hold at level k by a member p of pair M is a split of the level pair's column:
-N_k = p* c with c = 1 - 6t gives m_k = cplus(k_p, t) (K55 `cplus_spec`), and the same for N'_k at column -m_k.
Decided by K55: yes. Prediction: 0 exceptions on the 259 holds.
C4 (the converging statement). Prediction: no tied column is forced to be a twin member by these maps; the object
that would have to exist is a split of the level pair's column m_k (or -m_k) whose piece is the column of a twin
member above R. Stated as OPEN with that object.

Scorecard.

| Item | Prediction | Result |
|---|---|---|
| A1 composition and commutation | PROVED | PROVED (`lucV_comp`, `tc_lucV`, `lucV_tc`, `lucV_level`) |
| A2 fixed points of C_a | PROVED | PROVED (`lucV_one`, `lucV_neg_one`) |
| A3 transfer law | PROVED | PROVED (`lucV_sub_dvd`, `lucV_odd_dvd`, `six_transfer`, `level_transfer`, `gate_transfer`) |
| A4 undo on tree classes / bare converse | PROVED / FALSE AS STATED with an instance | PROVED (`tree_undo`) / FALSE AS STATED: base 1, q = 127, a = 7 |
| A5 tower form | PROVED (corollary of K54 + K59) | PROVED (`tower_lower`, `tower_upper`) |
| B1 layer shift | PROVED | PROVED (`layer_shift`, `layer_shift_even`) |
| B2 one orbit | PROVED; G2 0 exceptions | PROVED (`tree_orbit`, `tree_orbit_class`); 0 exceptions on 75 primes |
| B3 offset form | WRITTEN | WRITTEN |
| B4 two spines | WRITTEN, no further relation | WRITTEN |
| C2 holds on tied columns | exactly 1 (base 1, pair 33) | 1 pair (base 1, pair 33), both members: 2 holds of 259 |
| C3 holds are splits of the level pair column | 0 exceptions | 0 exceptions of 259 |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK60Transfer.lean`, importing `LineSK59Pair`; 22 theorems, built alone on one
  thread, exit 0, empty log. Audit `session99_axioms.txt`: 786 theorems in 63 files, 0 sorryAx; the K60 theorems rest
  on propext, Quot.sound and (18 of them) Classical.choice; 4 use fewer than the three. The plain
  `lake env lean` again started lean with an empty search path on this machine; the build and the audit passed
  LEAN_PATH, read from `lake env`, to lean directly (same oleans, same command otherwise).
- Script `session99.py`, output `session99_out.txt`. Ranges: symbolic checks for a in {1, 5, 7, 11, 13}, k = 1, 2;
  transfer and converse on n <= 40, primes 5 <= q < 400, a in {5, 7, 11, 13}; one orbit on the 75 primes
  5 <= r < 1500 with e >= 2; holds on the 314 twin bases n <= 3000 and the twin pairs with 6M + 1 < 200000 (2159,
  717 with 3 | M).

## 3. Results

### Part A: the transfer law

Kernel (K60):
- `root_complex`, `lucV_comp`: C_a(C_b(x)) = C_(ab)(x) for every integer x. Mechanism: x = u + 1/u for a complex u,
  C_b(x) = u^b + u^(-b) (`lucV_field`), so C_a(C_b(x)) = u^(ab) + u^(-ab) = C_(ab)(x).
- `tc_lucV`, `lucV_tc`, `lucV_level`: T = C_3, so C_a T = C_(3a) = T C_a and C_a T^k = T^k C_a.
- `lucV_one`, `lucV_neg_one`: C_a(1) = 1 for a = +-1 mod 6 (C_(m+3)(1) = -C_m(1), period 6) and C_a(-1) = -1 for
  3 not dividing a (C_(m+3)(-1) = C_m(-1), period 3).
- `lucV_sub_dvd`: x - z divides C_a(x) - C_a(z). `lucV_odd_dvd`: x divides C_a(x) for odd a. `six_transfer`:
  6 | C_a(6n).
- `level_transfer`: for a = +-1 mod 6, T^k(x) - 1 divides T^k(C_a x) - 1 and T^k(x) + 1 divides T^k(C_a x) + 1.
  `gate_transfer`: every level-k row of the base X is a level-k row of C_a(X), on the same side. With n_a = C_a(6n)/6:
  every level row of base n is the same level row of base n_a.
- `tree_undo`: if a is prime to ord u, some C_a' brings C_a(x) back to x on the class x = u + 1/u. On a tree class
  (ord u = 3^j or 2 * 3^j) every a prime to 6 qualifies, so C_a permutes the tree.
- `tower_lower`, `tower_upper`: with T^k(6n) = 6 m_k (K54 `level_six`), q | 6M - 1 reads N_(k+1)(6n) through
  F_1(m_k, M) and N'_(k+1)(6n) through G_1(m_k, M); q | 6M + 1 swaps the sides. With K59's `triangle_one`
  (F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n)) the level-1 triangle acts at every level on the columns
  (m_k, M, m_k + M): level k + 1 of base n is level 1 of base m_k.

Checks: the symbolic identities for a in {1, 5, 7, 11, 13} (commutation, fixed points, C_a C_b = C_(ab) for
b in {2, 3, 4, 6}, the polynomial divisibility at k = 1, 2, 6 | C_a(6n)): 0 mismatches. Transfer of level rows on
n <= 40, q < 400: 0 exceptions. The peer's G1 is confirmed.

FALSE AS STATED (pre-registered as false): "q a level row of n_a forces q a level row of n". Instance: base 1, q = 127,
a = 7: u_1 has order 63 = 7 * 9 modulo 127; u_1^7 has order 9, so 127 is a gate of n_7 = C_7(6)/6 at level 1 on side
N', while 127 divides no level number of base 1. 135 such gate instances in the range.
Counterpoint: the forward law holds without exception, and on tree classes the map is undone (`tree_undo`).
Adjudication: C_a is a permutation of the tree of q, and it also folds into the tree the classes whose order is
c * 3^j times primes dividing a (here 7). The transfer is a map from the bases into the bases that keeps every level
row; the tree of q is closed under it and is the image of more than itself.

### Part B: the tree as one orbit

Kernel (K60):
- `layer_shift`: ord u = c * 3^(i+j), b = 3^i d with d prime to 3c gives ord u^b = c * 3^j: C_b moves a class down
  i layers and keeps its side. `layer_shift_even`: ord u = 2 * 3^(i+j), b = 3^i * 2 * d' with d' prime to 3 gives
  ord u^b = 3^j: an even offset sends side N to side N'.
- `tree_orbit`: in a field, w of order N and u^N = 1 give u = w^b with b < N (w is a primitive N-th root, and the
  N-th roots of unity of a field are its powers). `tree_orbit_class`: with s = w + 1/w an integer class (the spine
  when N = 2 * 3^e), every u + 1/u is C_b(s).

Measured on the 75 primes 5 <= r < 1500 with e >= 2: the gate classes are exactly {C_b(s) : 1 <= b < 2 * 3^e,
v3(b) <= e - 2} for the spine s; C_b moves the spine to layer e - v3(b), side N for odd b and N' for even b; every
C_b with gcd(b, 6) = 1 permutes each layer and keeps the side. 0 exceptions. The peer's G2 is confirmed.

Written (B3, the offset form): r is a gate of base n iff 6n = C_b(s_r) mod r for an offset b with v3(b) <= e - 2;
the level is e - 1 - v3(b), the side is N for odd b and N' for even b. The base's own level walk is
T^k(6n) = C_(3^k)(6n): an offset of the same kind, applied to 6n instead of to the spine. Read together: the gates of
n at level k are the primes r whose spine reaches 6n with an offset of 3-valuation e(r) - 1 - k.

Written (B4, the two spines of a twin pair): both members of the pair M have e = 1 + v3(M) (K59 `pair_depth`). In
the pair coordinate y = n/M the lower tree is the root set of T^(j-1)(y) - 1 (side N) and T^(j-1)(y) + 1 (side N')
modulo 6M - 1, and the upper tree the root set of the same two polynomials modulo 6M + 1 with the side names
exchanged in the base coordinate. A spine of the lower member is a root of T^(e-1)(y) - 1 of exact layer e mod
6M - 1; a spine of the upper member (side N in the base coordinate) is minus a root of T^(e-1)(y) + 1 of exact layer
e mod 6M + 1. Beyond the shared polynomials the two spines are residues to two different moduli, and the pair's
two conditions on a base are independent residue conditions (CRT).

### Part C: the converging step

Which pairs the maps tie to a base n, and what each holds:

| map | tied column | what it holds |
|---|---|---|
| tower | m_k = T^k(6n)/6 | both legs of n at level k, opposite sides, by construction (members N_k, N'_k) |
| transfer | C_a(6 m_k)/6 = m_k(n_a) | members C_a(T_k) -+ 1: multiples of N_k and N'_k (A3), composite for a > 1 |
| triangle on the tower | m_(k-1) + m_k, n + m_1 | a leg of n only through a prime of N_k N'_k that also divides 6(m_(k-1) + m_k) -+ 1 |

The transferred level pairs are never twin pairs above the base: C_a(Y) - 1 = (Y - 1) Q and C_a(Y) + 1 = (Y + 1) Q'
with |Q|, |Q'| > 1 for a > 1 and |Y| >= 6 (checked: 0 twin pairs among the 240 transferred level-0 pairs of the first
60 twin bases).

Measured holds (314 twin bases n <= 3000; twin pairs above the base with 6M + 1 < 200000):

| Count | Value |
|---|---|
| one-leg holds | 259 |
| holds whose pair column is a tied column (m_k, m_(k-1) + m_k, n + m_1, C_a(6 m_k)/6) | 2, both at base 1, pair 33 = m_1 (197 and 199) |
| holds that are a split of the level pair's column | all (an identity, K55 `cplus_spec`; the 259 cases check the script) |
| both-leg holds below the base, any form (both members level rows, any levels and sides) | 63 |
| both-leg holds below the base, C1 form (same level, opposite sides) | 28 |

The split reading (decided by K55 `cplus_spec`): a hold at level k on side N by the row p is a factorisation
-N_k = p* c with c = 1 - 6t, and then the level pair's column is m_k = cplus(k_p, t) = k_p + t - 6 k_p t; a hold on
side N' is N'_k = p* c and -m_k = cplus(k_p, t). So every hold of a twin pair on a base is a piece of the level
pair's column (left leg) or of its mirror column (right leg). This is an identity for every prime dividing N_k or
N'_k (correction after the peer's check, recorded in session 100); the 259 cases are a check of the script.

## 4. Mechanism in one paragraph

The Chebyshev maps C_a are the base-to-base form of the cube map: C_a(u + 1/u) = u^a + u^(-a), C_a C_b = C_(ab),
T = C_3, so every C_a commutes with the level walk and fixes 1 and -1 when a is prime to 6. Hence a level row of n
divides the same level number of n_a = C_a(6n)/6: the level rows travel along C_a. For one prime r, the same maps
read in Z/r make the gate tree one orbit: a spine s (a root of unity of order 2 * 3^e in u) generates every class as
C_b(s), the 3-valuation of the offset b fixing the layer and its parity fixing the side. The tower turns level k + 1
of base n into level 1 of base m_k, so the triangle of session 98 acts at every level on the columns
(m_k, M, m_k + M). Every pair the maps tie to n is n's level pair or a pair whose members are multiples of n's level
numbers; every twin pair that holds a leg of n is a cplus-piece of the level pair's column m_k or of its mirror -m_k.

## 5. The statement left. OPEN

Statement (the split form of the converging step). For every twin base n there are a level k >= 1 and a split
m_k = cplus(k_p, t) (left leg, -N_k = p* (1 - 6t)) or -m_k = cplus(k_p, t) (right leg, N'_k = p* (1 - 6t)) whose
row p is a twin member above R, or from whose row p a walk of arrows above R reaches a twin member.

Where it stopped: the transfer law, the one-orbit law and the tower-triangle carry n only to its level pairs and to
pairs whose members are multiples of its level numbers; none of them produces a pair outside the splits of m_k and
-m_k. The object that would have to exist is a split of the level pair's column (or of its mirror) whose piece is the
column of a twin member above R; what would have to be excluded is that every piece of every split of m_k and -m_k,
at every level, is the column of a non-twin row or of a row below R (or opens only walks that end below R or at
non-twin rows).

Next test (proposal). The aligned mirror split: a pair M whose lower member splits m_k and whose upper member splits
-m_k at the same level (the C1-form both-leg hold, (36M^2 - 1) | F_k(n, M)). The level pair is one such M for every
base; the range has 28 more below the base. In the offset form both members carry spines of the same depth, and the
alignment is one offset condition on the composite gear 36M^2 - 1 = (6M)^2 - 1 (the CRT of the two spines). Build the
tree of the composite gear (6M)^2 - 1 in the pair coordinate, kernel the alignment as one offset statement, and read
the 28 aligned pairs and the level pairs through it.

## 6. Ledger

| Statement | Status |
|---|---|
| C_a C_b = C_(ab); C_a T^k = T^k C_a | PROVED (`lucV_comp`, `lucV_level`) |
| C_a(1) = 1 (a = +-1 mod 6), C_a(-1) = -1 (3 not dividing a) | PROVED (`lucV_one`, `lucV_neg_one`) |
| transfer law: level rows of n are the same level rows of n_a = C_a(6n)/6 | PROVED (`level_transfer`, `gate_transfer`, `six_transfer`) |
| C_a undone on tree classes | PROVED (`tree_undo`) |
| bare converse of the transfer | FALSE AS STATED (base 1, q = 127, a = 7) |
| tower form, the triangle at every level | PROVED (`tower_lower`, `tower_upper` with `triangle_one`) |
| layer shift by the offset | PROVED (`layer_shift`, `layer_shift_even`) |
| every tree class is C_b of one spine | PROVED (`tree_orbit`, `tree_orbit_class`); MEASURED on 75 primes, 0 exceptions |
| gate condition as an offset from the spine | WRITTEN |
| the two spines of a twin pair | WRITTEN |
| every hold is a split of m_k or -m_k | PROVED (K55 `cplus_spec`), an identity; the 259 cases check the script |
| holds on tied columns | MEASURED: base 1, pair 33 only |
| the converging step in split form | OPEN (section 5) |

The peer's G1, G2 and G3 are confirmed (G3 is prior art: a finite-order element of PGL2(Q) has order 1, 2, 3, 4 or 6;
the higher levels carry the transfer through C_a and the tower). One prediction was refuted in the sense
pre-registered for it: the bare converse is false, as predicted.
