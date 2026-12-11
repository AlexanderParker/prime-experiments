# Session 98, line S: the gate tree of a prime r, and the two trees of a twin pair read as one

Parent: session 97 (the order law of the level rows in the kernel, the classification over all levels; K58).
Spawned by session 97's proposed next test: K58 makes a prime's membership in a level number a property of the
single class 6n mod r, through the order of u (u + 1/u = 6n). This session builds the object behind that condition
for one prime r (the gate tree), then sets the trees of the two members of a twin pair side by side, because a twin
pair is the mirror pair of columns (m, -m).

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, T(x) = x^3 - 3x (`Tc`, K37), T_k = T^k(X), N_k = T_k - 1, N'_k = T_k + 1. Signed row
r* = r if r = 1 mod 6, else -r; column k_r = -(r* - 1)/6; arrow r -> r' iff r' | r* - 2. For a prime r >= 5, a
class x mod r is written x = u + 1/u with u in the algebraic closure of Z/r; T is u -> u^3, x -> -x is u -> -u.
Layer j of r: the classes with ord u in {3^j, 2 * 3^j}; layer 1 = {1, -1}. Gate classes: layers j >= 2. By K58,
r is a gate of n at level j - 1 iff 6n mod r is a class of layer j (side N for 2 * 3^j, side N' for 3^j).
e(r) = v3(r^2 - 1). A twin pair (r, r + 2) = (6m - 1, 6m + 1); the lower member sits at column m, the upper at
column -m.

### Part A: the tree of one prime (kernel)

A1 (odd symmetry). T^k(-x) = -T^k(x); hence q | T_k(X) - 1 iff q | T_k(-X) + 1 (the side swap).
Decided by K50..K58? In part: K38 has `Tc_neg` (one step). The iterate and the side swap are one induction.
Prediction: PROVED (kernel).

A2 (the layer map). ord(u^3) = ord(u)/3 when 3 | ord u; so u of order c * 3^(j+1) goes to u^3 of order c * 3^j, and
T sends layer j + 1 to layer j, keeping the side. Decided by K58? Yes at the level of classes: T_(k+1)(X) =
T_k(T(X)) and K58's order law applied at X and at T(X) gives it. The group step itself is one Mathlib lemma
(`orderOf_pow_of_dvd`). Prediction: PROVED (kernel), the group form and the class form.

A3 (the depth bound). r a gate at level k (r | N_k or r | N'_k) forces 3^(k+1) | r - 1 or 3^(k+1) | r + 1, hence
3^(k+1) | r^2 - 1. Mechanism: u is a root of z^2 - xz + 1 with x in Z/r; the r-th power map fixes the coefficients,
so u^r is again a root, hence u^r = u or u^r = 1/u; so ord u divides r - 1 or r + 1, and ord u = c * 3^(k+1).
Decided by K58? No: K58 never uses the r-th power map. Prediction: PROVED (kernel). Consequence with K52's
`level_own_column`: a gate of level k sits at a column divisible by 3^k (the gate column law), for every prime gate,
twin or not. Prediction: PROVED (kernel).

A4 (three to one). T(x) - T(y) = (x - y)(x^2 + xy + y^2 - 3): at most three classes over each class; and for
w^3 = 1, zw + 1/(zw) has the same image as z + 1/z. The count "layer j has 2 * 3^(j-1) classes, exactly j =
1..e(r)" is the cyclic-group count of the elements of order 3^j and 2 * 3^j in the group of u with u^(r-1) = 1 or
u^(r+1) = 1 (prior art: cyclic groups; F_r^* and the norm-1 torus of F_(r^2) are cyclic of orders r - 1 and r + 1).
Prediction: the factorisation and the fibre identity PROVED (kernel); the count WRITTEN ONLY, checked against the
peer's F1 on 5 <= r < 3000 with 0 exceptions.

### Part B: the twin pair (kernel)

B1 (equal depth). (6m - 1)^2 - 1 = (6m - 2) 6m and (6m + 1)^2 - 1 = (6m + 2) 6m, with 3 prime to 6m -+ 2; so for
every j, 3^j divides either one iff 3^j | 6m. Both members have e = v3(6m) = 1 + v3(m). Decided by K50..K58? No
(arithmetic, new). Prediction: PROVED (kernel). Check: the peer's F2 on the 80 twin pairs with m < 500.

B2 (the arrow 2-cycle). Lower member: r* = 1 - 6m (column m), r* - 2 = -(6m + 1). Upper member: r* = 6m + 1 =
1 - 6(-m) (column -m), r* - 2 = 6m - 1. In the K56 form 2 - r* = q* s both steps have cofactor s = 1 (column 0):
the pair is its own mirror walk, columns m -> -m -> m. Decided? No named kernel statement; it is two ring
identities. Prediction: PROVED (kernel).

B3 (gate twin member). A twin member 6m -+ 1 that is a gate at level k has 3^k | m. Decided by K52 + A3: A3 gives
3^(k+1) | r* -+ 1, and `level_own_column` gives 3^k | column = +-m. So it is decided once A3 is in the kernel, and
`arrow_inherit_column` (K54) is the arrow form of the same column law. Prediction: PROVED (kernel), as a corollary.

### Part C: the pair as a mirror (the open question of this session)

Theory. In the pair's own coordinate the base is read through one number. Modulo r = 6m - 1, 6m = 1, so
X = 6n = n/m; modulo r + 2 = 6m + 1, 6m = -1, so X = -n/m. Write y = n/m. By A1 the right leg reads the walk of -y,
the mirror of the left leg's walk of y. Homogenise: H_0(a, b) = a, H_(k+1)(a, b) = H_k^3 - 3 H_k b^(2 * 3^k), so
H_k(a, 1) = T^k(a) and H_k(ca, cb) = c^(3^k) H_k(a, b). Put F_k(n, m) = H_k(n, m) - m^(3^k) and
G_k(n, m) = H_k(n, m) + m^(3^k).

C1 (the pair form). For every n, m, k and every q dividing 6m - 1:
  q | N_k(6n) iff q | F_k(n, m), and q | N'_k(6n) iff q | G_k(n, m);
for every q dividing 6m + 1:
  q | N'_k(6n) iff q | F_k(n, m), and q | N_k(6n) iff q | G_k(n, m).
So the left leg of the lower member (side N at 6m - 1) and the right leg of the upper member (side N' at 6m + 1) are
read off one integer F_k(n, m); the pair holds both legs of the base at level k (lower N, upper N') iff
(36m^2 - 1) | F_k(n, m). Decided by K58? No. Prediction: PROVED (kernel). Check: n <= 300, twin pairs m <= 2000,
k <= 3, 0 exceptions. Refuted by any (n, m, k) that fails.

C2 (mirror of the form). H_k(-a, b) = -H_k(a, b), so F_k(-n, m) = -G_k(n, m): the side swap A1 in the pair
coordinate. Prediction: PROVED (kernel).

C3 (the level-1 triangle). F_1(n, m) = n^3 - 3nm^2 - m^3 is Shanks' simplest cubic at a = 0 in homogeneous form;
its roots are permuted by y -> -1/(1 + y). Prediction: the integer identities
  F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n)
hold (kernel), so one integer carries three base-pair readings on the columns n, m, n + m:
(base n, pair m: lower N, upper N'), (base m, pair n + m: lower N', upper N), (base n + m, pair n: lower N',
upper N). On classes: the three side-N classes of layer 2 of every prime r = +-1 mod 9 form one orbit of
y -> -1/(1 + y), and the three side-N' classes one orbit of y -> 1/(1 - y). Check: primes 5 <= r < 3000 with
9 | r^2 - 1, 0 exceptions. Prediction for layer 3: the same map does not keep layer 3 (refuted if it keeps it at
every r).

C4 (the converging step). From a twin base n, which pair (6m - 1, 6m + 1) with 3 | m holds n's class at some depth.
Prediction: by C1 the question becomes a divisibility of the norm form F_k(n, m) or G_k(n, m) by 6m -+ 1, with the
pair's two conditions independent of each other except through the shared integer; no law of this session forces a
twin pair to divide it. Measured: for the 314 twin bases n <= 3000, the twin pairs m with n < m and 6m + 1 < 200000
that hold one leg, and those that hold both legs at one level (36m^2 - 1 | F_k or G_k). Prediction: both-leg holds
exist but are rare (fewer than 20 over all bases); one-leg holds reproduce session 97's 205 bases when restricted to
pairs (both members prime). Refuted if no both-leg hold exists in the range, or if they are common (over 100).

Scorecard.

| Item | Prediction | Result |
|---|---|---|
| A1 odd symmetry, side swap | PROVED | PROVED (`level_neg`, `side_swap`) |
| A2 layer map | PROVED | PROVED (`layer_order`, `layer_down`, `cube_field`) |
| A3 depth bound, gate column law | PROVED | PROVED (`frob_root`, `order_frob`, `gate_depth`, `gate_column`) |
| A4 fibre identity / count | PROVED / WRITTEN, 0 exceptions | PROVED (`tc_fiber`, `fiber_field`) / WRITTEN, 0 exceptions on 428 primes |
| B1 equal depth | PROVED | PROVED (`pair_depth`); 0 exceptions on 80 pairs |
| B2 arrow 2-cycle | PROVED | PROVED (`pair_two_cycle`) |
| B3 gate twin member 3^k divides m | PROVED (corollary of A3 + K52) | PROVED (`pair_gate_column`) |
| C1 pair form | PROVED, 0 exceptions | PROVED (`pair_form_lower`, `pair_form_upper`, `pair_both`); 0 exceptions in 1,155,200 cases |
| C2 mirror of the form | PROVED | PROVED (`pairH_neg`) |
| C3 triangle; Moebius orbit on layer 2 | PROVED, 0 exceptions; layer 3 not kept | PROVED (`triangle_one`); 142 of 142 orbits; layer 3 kept at 0 of 47 primes |
| C4 both-leg holds | exist, fewer than 20 | 1 above the base (base 1, pair 33: the level pair), 63 below the base |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK59Pair.lean`, importing `LineSK58Order`; 23 theorems and the definition
  `pairH`; built alone on one thread, exit 0, empty log. Audit `session98_axioms.txt`: 764 theorems in 62 files,
  0 sorryAx; the K59 theorems rest on propext, Quot.sound and (14 of them) Classical.choice; 9 use fewer than the
  three.
- Script `session98.py`, output `session98_out.txt`. Ranges: primes 5 <= r < 3000 (428) for the trees; the order
  cross-check on r < 600, every class; twin pairs m < 500 (80) for the depth; the pair form on -60 <= n <= 300,
  1 <= m <= 400 with 6m -+ 1 prime or not, k = 0..3; the triangle on |n|, |m| <= 30; the holds on the 314 twin bases
  n <= 3000 against the 2159 twin pairs with 6m + 1 < 200000 (717 with 3 | m).
- Build note: in this session `lake env lean` started lean without the project's search path (LEAN_PATH empty in
  the child although `lake env` prints it). The build and the audit pass LEAN_PATH, read from `lake env`, to lean
  directly.

## 3. Results

### Part A: the tree of one prime

The tree, measured on all 428 primes 5 <= r < 3000 (layers read as the classes x with T^(j-1)(x) = 1, side N, or
= -1, side N'; this orbit reading agrees with the order reading of K58 on every class of every prime below 600,
0 exceptions):

| Check | Exceptions |
|---|---|
| layers are exactly j = 1..e(r), e(r) = v3(r^2 - 1) | 0 |
| layer j >= 2 has 2 * 3^(j-1) classes | 0 |
| T maps layer j onto layer j - 1, every class three times, side kept | 0 |
| x -> -x keeps the layer and swaps the side | 0 |
| a gate of level k = j - 1 has 3^(k+1) dividing r - 1 or r + 1, and 3^k dividing the column k_r | 0 |

The peer's F1 is confirmed.

Kernel (K59):
- `level_neg`: T^k(-X) = -T^k(X). `side_swap`: q | T_k(X) - 1 iff q | T_k(-X) + 1.
- `layer_order`: in any monoid, ord u = c * 3^(j+1) gives ord u^3 = c * 3^j. `cube_field`: T(u + 1/u) =
  u^3 + 1/u^3. `layer_down`: q | N_(k+1)(X) iff q | N_k(T X), and the same for N'. Together: T sends layer j + 1 to
  layer j and keeps the side.
- `frob_root`: for u in the algebraic closure of Z/q with u + 1/u = X, u^q = u or u^q = 1/u. The q-th power map fixes
  X (Fermat in Z/q) and is additive in characteristic q, so u^q is again a root of z^2 - Xz + 1, whose roots are u
  and 1/u. `order_frob`: ord u divides q - 1 or q + 1. `gate_depth`: q | N_k or q | N'_k forces 3^(k+1) | q - 1 or
  3^(k+1) | q + 1.
- `gate_column`: with K52's `level_own_column`, every prime gate of level k sits at a column divisible by 3^k. This
  holds for every prime row of every level number, twin or not; K52 had it under the hypothesis p* = +-1 mod 3^(k+1),
  which `gate_depth` now supplies.
- `tc_fiber`: T x - T y = (x - y)(x^2 + xy + y^2 - 3), so at most three classes lie over a class. `fiber_field`: for
  w^3 = 1, T(zw + 1/(zw)) = T(z + 1/z); the three classes over T(x) are zw^i + 1/(zw^i).

Written only (A4, the count): the u with u^(r-1) = 1 form the cyclic group F_r^*, the u with u^(r+1) = 1 and norm 1
form the cyclic torus of order r + 1 in F_(r^2); 3 divides exactly one of r - 1, r + 1, so the elements of order 3^j
lie in one of the two groups and number 2 * 3^(j-1) when 3^j | r^2 - 1, none otherwise. The pairs {u, 1/u} give
3^(j-1) classes of order 3^j (side N') and 3^(j-1) of order 2 * 3^j (side N): 2 * 3^(j-1) classes per layer, layers
1..e(r). Prior art: cyclic groups; the orders of F_q^* and of the norm-1 torus.

### Part B: the twin pair

- `pair_depth`: (6m - 1)^2 - 1 = (6m - 2) 6m and (6m + 1)^2 - 1 = (6m + 2) 6m, with 3^j prime to 6m -+ 2; for every j,
  3^j divides either one iff 3^j | 6m. Both members have e = v3(6m) = 1 + v3(m). Measured on the 80 twin pairs with
  m < 500: 0 exceptions; the lower member's 3-part is in the torus (3 | r + 1), the upper's in Z/r^* (3 | r + 2 - 1)
  for all 80; gate layers exist iff 3 | m (24 of 80). The peer's F2 is confirmed.
- `pair_two_cycle`: lower r* = 1 - 6m (column m), r* - 2 = -(6m + 1); upper r* = 6m + 1 = 1 - 6(-m) (column -m),
  r* - 2 = 6m - 1. In the form 2 - r* = q* s both steps have cofactor s = 1 (column 0). The pair is a 2-cycle of
  arrows on the columns m, -m: its own mirror walk. The peer's F3 is confirmed.
- `pair_gate_column`: a member 6m -+ 1 that is a gate at level k has 3^k | m. Decided by `gate_depth` and K52's
  `level_own_column`; K54's `arrow_inherit_column` is the same column law reached along an arrow.

### Part C: the pair as a mirror

C1, the pair form (PROVED, `pair_form_lower`, `pair_form_upper`, `pair_both`). The homogeneous level form
H_0(a, b) = a, H_(k+1)(a, b) = H_k^3 - 3 H_k (b^2)^(3^k) has H_k(a, 1) = T^k(a) (`pairH_one`) and
H_k(ca, cb) = c^(3^k) H_k(a, b) (`pairH_homog`), and depends on b only through b^2 (`pairH_mod`: d | b^2 - 1 gives
d | H_k(a, b) - H_k(a, 1)). With F_k(n, m) = H_k(n, m) - m^(3^k) and G_k(n, m) = H_k(n, m) + m^(3^k):

| modulus | q divides N_k(6n) iff | q divides N'_k(6n) iff |
|---|---|---|
| any q dividing 6m - 1 | q divides F_k(n, m) | q divides G_k(n, m) |
| any q dividing 6m + 1 | q divides G_k(n, m) | q divides F_k(n, m) |

Mechanism: modulo 6m -+ 1, (6m)^2 = 1, so T_k(6n) = H_k(6n, 1) = H_k(6n, 6m) = 6^(3^k) H_k(n, m), and
(6m)^(3^k) = +-1 (3^k is odd). The factor 6^(3^k) is prime to q. Measured: 1,155,200 cases, 0 exceptions.

Reading. In the pair coordinate y = n/m the two members read one rational walk y, T(y), T^2(y), ...: the lower member
reads it modulo 6m - 1, the upper member reads it modulo 6m + 1. In the base coordinate X = 6n the upper member sees
-y (X = -n/m modulo 6m + 1), so its sides are named the other way round. The left leg of the lower member (side N) and
the right leg of the upper member (side N') are the two prime readings of one integer F_k(n, m); the pair holds both
legs of the base at level k, on opposite sides, iff (36m^2 - 1) | F_k(n, m) (or G_k, with the sides exchanged). The
peer's F4 is confirmed in this exact form. F_k and G_k are, up to the factor m^(3^k), the minimal polynomials of
2cos(pi/3^(k+1)) and 2cos(2pi/3^(k+1)) (prior art: Watkins and Zeitlin, minimal polynomials of 2cos(2pi/n)), so
F_k(n, m) is the norm form of the real cyclotomic field of conductor 2 * 3^(k+1) at the point n - m theta.

C2 (PROVED, `pairH_neg`): H_k(-a, b) = -H_k(a, b), so F_k(-n, m) = -G_k(n, m): the side swap of A1 in the pair
coordinate.

C3, the level-1 triangle (PROVED, `triangle_one`): F_1(n, m) = n^3 - 3nm^2 - m^3 = G_1(m, n + m) = -G_1(n + m, n).
F_1(y, 1) = y^3 - 3y - 1 is the simplest cubic of Shanks at a = 0 (prior art), whose roots are permuted by
y -> -1/(1 + y). One integer carries three base-pair readings on the columns n, m, n + m:

| base | pair | lower member reads | upper member reads |
|---|---|---|---|
| n | m | side N (F_1) | side N' (F_1) |
| m | n + m | side N' (G_1) | side N (G_1) |
| n + m | n | side N' (G_1) | side N (G_1) |

so a prime dividing one of the three readings divides the other two integers. On classes: at each of the 142 primes
r < 3000 with 9 | r^2 - 1, the three side-N classes of layer 2 form one 3-cycle of y -> -1/(1 + y), and the three
side-N' classes one 3-cycle of y -> 1/(1 - y) (the conjugate by x -> -x). The map is a tooth map of layer 2 with the
same coefficients at every prime. At the 47 primes with 27 | r^2 - 1 the map keeps layer 3 at none: the 3-cycle belongs to the
cubic F_1 alone, and the degree-9 form F_2 carries no rational map of this kind in the measured range.

C4, the converging step. The holds of twin pairs on the twin bases (314 bases n <= 3000; twin pairs m > n with
6m + 1 < 200000; by `pair_gate_column` only the 717 pairs with 3 | m can hold a base at level k >= 1):

| Count | Value |
|---|---|
| one-leg holds (a member of the pair is a level row of the base) | 259 = 116 lower + 143 upper |
| of them at level 1 | 68 (session 97's j = 2 passes) |
| bases with a one-leg hold | 170 (session 97's 170 bases with a pass) |
| both-leg holds above the base | 1: base 1, pair 33 = (197, 199), level 1, lower N, upper N' |
| both-leg holds with the pair below the base | 63 (for example base 30, pair 3 = (17, 19), level 1) |

The one both-leg hold above the base is the base's own level pair. K54's `level_six` gives 6 | T_k(6n), so
m_k = T_k(6n)/6 is a column and N_k = 6 m_k - 1, N'_k = 6 m_k + 1: the two legs at level k are the two members of
the pair at the mirror columns (m_k, -m_k). By C1 this pair holds both legs of the base at level k on opposite sides
for every base and every k, by construction (36 m_k^2 - 1 = N_k N'_k divides F_k(n, m_k)). The level pairs walk
m_0 = n, m_(k+1) = 36 m_k^3 - 3 m_k = m_k (36 m_k^2 - 3), with v3(m_k) = v3(n) + k (K55 `level_pair_v3`), so the
trees of both members of m_k reach layer k + 1, the depth of a gate at level k (B1). Base 1: m_1 = 33,
(197, 199) is a twin pair. For the other twin bases n <= 9, m_1 = 282, 963, 4485, 12327, and the level pairs are
not twin pairs (1691 = 19 * 89 and 5777 = 53 * 109 at m = 282 and 963).

## 4. Mechanism in one paragraph

A prime r carries a tree of classes rooted at {1, -1}: layer j is the classes x = u + 1/u with ord u = 3^j or 2 * 3^j;
the cube map u -> u^3 is T and sends each layer three to one onto the layer below; u -> -u is x -> -x and swaps the
sides N and N'; the r-th power map sends u to u or 1/u, so the tree stops at depth e(r) = v3(r^2 - 1). A twin pair
(6m - 1, 6m + 1) has two trees of the same depth 1 + v3(m). Written in the pair's coordinate y = n/m, the two trees
are the root sets of the same integer polynomials T^k(y) -+ 1 read modulo 6m - 1 and 6m + 1, and the base n enters
both through one integer F_k(n, m) (or G_k): the left leg of one member and the right leg of the other are tied by
construction. Every base has one pair tied to it at every level, its level pair m_k = T_k(6n)/6, whose members are
its own level numbers N_k and N'_k.

## 5. The statement left. OPEN

Statement (the level-pair form of the converging step). For every twin base n there is a level k >= 1 such that one
of the two members of the level pair m_k = T_k(6n)/6, or of a pair m reached from them by a walk of arrows above R,
is a twin member; equivalently (session 97's form), a gate p of n with a walk to a twin member above R. Where it
stopped: C1 ties the two members of every pair to one integer, and the level pair holds both legs at every level by
construction; no law of this session forces either member of a pair to be prime. The twin pairs that hold one leg of
a base are fixed by the classes n/m mod 6m -+ 1 in the two trees, one tree per member; the pair form makes the two
conditions two prime readings of one integer and leaves them independent of each other.

Next test (proposal). The level-1 triangle is the one place where the tie crosses pairs: F_1(n, m) is read by the
pairs m, n + m and n at once. Put the triangle on the level pair: F_1(n, m_1) is divisible by N_1 N'_1, so the
integers G_1(m_1, n + m_1) and G_1(n + m_1, n) carry the same factors; read which bases and pairs this places on the
base's own twin pair (6n - 1, 6n + 1) and on the pair n + m_1, kernel the readings, and measure whether a twin
member of the pair n + m_1 or of the pair m_1 is forced to be a level row of a base tied to n.

## 6. Ledger

| Statement | Status |
|---|---|
| T^k(-x) = -T^k(x); side swap | PROVED (`level_neg`, `side_swap`) |
| T sends layer j + 1 onto layer j, side kept | PROVED (`layer_order`, `layer_down`, `cube_field`) |
| u^q = u or 1/u; ord u divides q -+ 1; gate depth 3^(k+1) divides q -+ 1 | PROVED (`frob_root`, `order_frob`, `gate_depth`) |
| a prime gate of level k sits at a column divisible by 3^k | PROVED (`gate_column`) |
| at most three classes over a class; zw^i + 1/(zw^i) share the image | PROVED (`tc_fiber`, `fiber_field`) |
| layer j has 2 * 3^(j-1) classes, j = 1..e(r) | WRITTEN; MEASURED on 428 primes, 0 exceptions |
| equal depth 1 + v3(m) of the twin pair | PROVED (`pair_depth`) |
| the twin pair is a 2-cycle of arrows, cofactor 1, columns m, -m | PROVED (`pair_two_cycle`) |
| a gate twin member of level k has 3^k dividing m | PROVED (`pair_gate_column`) |
| the pair form (one integer F_k or G_k for both members, sides swapped) | PROVED (`pair_form_lower`, `pair_form_upper`, `pair_both`) |
| F_k(-n, m) = -G_k(n, m) | PROVED (`pairH_neg`) |
| the level-1 triangle F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n) | PROVED (`triangle_one`) |
| y -> -1/(1 + y) is a 3-cycle on the side-N classes of layer 2 at every prime with 9 dividing r^2 - 1 | WRITTEN (from the triangle at the roots); MEASURED on 142 primes, 0 exceptions |
| the same map keeps layer 3 | MEASURED: at 0 of 47 primes |
| holds of twin pairs above the base on both legs | MEASURED: 1 (the level pair of base 1) on 314 bases |
| the converging step in level-pair form | OPEN (section 5) |

No prediction of this session was refuted. The peer's F1 to F4 are confirmed (F4 in the exact form C1).
