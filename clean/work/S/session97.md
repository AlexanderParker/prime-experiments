# Session 97, line S: the order law of the level rows, and the classification over all levels

Parent: session 96 (the alignment law at every depth, the size law, the one-leg form; K57). Spawned by session 96's
proposed next test: the level conditions put the base n in classes modulo |p| q, and the order law of session 91
(written there, not in the kernel) turns membership of a prime in the level orbit into one statement about the
order of a single element, for all levels at once. This session puts the order law in the kernel and rewrites the
open statement in that form, with no level index left.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, level orbit T_0 = X, T_(k+1) = T(T_k) with T(Y) = Y^3 - 3Y (`Tc`, K37);
N_k = T_k - 1, N'_k = T_k + 1 (N_0 = L, N'_0 = R). Lucas sequence V_0 = 2, V_1 = X, V_(m+2) = X V_(m+1) - V_m.
For a prime q >= 5, u is a root of z^2 - X z + 1 in a field of characteristic q (F_q or F_(q^2); in the kernel, any
field, and for existence the algebraic closure of Z/q); u != 0 and u + 1/u = X.

### Part 1: the kernel

Do K50 to K57 decide it? No. K50 to K57 carry the level orbit only through `Tc`, `level_six`, `level_pair_v3`,
`level_own_column` and `level_row_size`; none of them names u, the Lucas sequence or an order. K37's
`step_coprime` and `orbit_coprime` give one consequence (a row of X^2 - 1 divides no later level number).

Statement 1a (Dickson identity): V_(n+d) V_n = V_(2n+d) + V_d for all n, d; hence V_(3m) = V_m^3 - 3 V_m and
T_k(X) = V_(3^k). Prediction: PROVED (kernel), by a two-step induction on n with d free.
Statement 1b (Lucas bridge): in any field with u + 1/u = X, V_m = u^m + u^(-m); V_m = 2 iff u^m = 1; so
ord(u) | m iff q | V_m - 2. Prediction: PROVED (kernel).
Statement 1c (the w-step): in a field with 2 != 0 and 3 != 0 and w != 0: w + 1/w = 1 iff ord(w) = 6, and
w + 1/w = -1 iff ord(w) = 3. Prediction: PROVED (kernel), from w^2 - w + 1 = 0 (resp. w^2 + w + 1 = 0).
Statement 1d (the order law): q | N_k iff ord(u) = 2 * 3^(k+1); q | N'_k iff ord(u) = 3^(k+1), for every prime
q >= 5 and every root u. Prediction: PROVED (kernel), from 1c with w = u^(3^k) and ord(u^m) = ord(u)/gcd(ord u, m).
The k = 0 case reads q | L iff ord(u) = 6 and q | R iff ord(u) = 3. Check: F1 of the peer reproduced on a bounded
range (n = 1..40, 5 <= q < 3000, k = 0..7) with 0 exceptions. Refuted by any triple that fails.

### Part 2: the classification over all levels

Do K50 to K57 decide it? No; it is a corollary of 1d.

Statement 2a: q is a level row of base n at some level k >= 1 iff ord(u) is 3^j or 2 * 3^j with j >= 2; the level is
k = j - 1, N for 2 * 3^j and N' for 3^j. Prediction: PROVED (kernel).
Statement 2b: a prime is a level row at most once per base: one level, one side. Prediction: PROVED (kernel), since
2 * 3^a != 3^b and 3^a = 3^b forces a = b.
Statement 2c: a level-k row satisfies 3^(k+1) | q - 1 or 3^(k+1) | q + 1. Written: ord(u) divides q - 1 (u in F_q) or
q + 1 (u in F_(q^2) outside F_q). Prior art: the rank of apparition of a Lucas sequence divides q - (D/q).
Tie: `level_own_column` turns 3^(k+1) | q* -+ 1 into 3^k | k_q, and `level_row_size` into |q| >= 6 * 3^k + 1.

### Part 3: the climb in order form

Do K50 to K57 decide it? They decide the walks (K55 to K57) and nothing about orders.

Statement 3a (rewrite): the depth-0 climb, "some level row above L + 2 at some level is a twin member", is exactly
"some twin member r > L + 2 has ord(u_n mod r) in {3^j, 2 * 3^j : j >= 2}". Prediction: PROVED by 2a.
Measured reading: the test "ord(u_n mod r) is a 3-power or twice one" needs one Lucas value, V at 2 * 3^J with
3^J the 3-part of r - (D/r); no level number is factored. Measure, for the twin bases n <= 3000 of session 96,
for which bases some twin member r with L + 2 < r < 200000 passes, and at which level. Prediction: the level-1
twin rows of session 96 (152 depth-0 landings) reappear exactly as the passes at j = 2; passes at j >= 3 are
fewer than the passes at j = 2.
Statement 3b: on the 147 depth >= 1 walks to twin ends (session 95's set), the start row has ord(u_n) = 18 (leg N)
or 9 (leg N'), i.e. j = 2, level 1. The twin end r is never itself a level row: ord(u_n mod r) is never 3^j or
2 * 3^j. Prediction: 0 of 147 ends. Refuted by any end that is a level row. Also read v3(ord(u_n mod r)) at the ends.
Statement 3c (what the order form fixes and what is free): the start row's order is fixed (18 or 9) by the leg;
the end's order is the end's own and the walk does not constrain it. Prediction: the ends' orders are not 3-smooth
times 2 (by 3b) and their 3-parts show no fixed value.

### Part 4: the statement left

Write the open statement in order form with no level index, and one next test as a proposal only.

## 2. Setup

Kernel: `C:/dev/primes/proofs/LineSK58Order.lean` (imports LineSK57Size), built alone on one thread (exit 0, empty
log); 23 theorems. Audit `session97_axioms.txt`: 741 theorems in 61 files, 0 sorryAx, 0 errors; the 23 new
theorems on propext, Classical.choice, Quot.sound, except `lucV_add_two` (no axioms).
Script `session97.py` (sympy), output `session97_out.txt`. Ranges: the Dickson identity on n = 1..10, k = 0..3;
the order law on n = 1..40, primes 5 <= q < 3000 not dividing 36n^2 - 4, k = 0..7 (136,280 triples); the Lucas
bridge on n = 1..10, q < 400, m < 200; the twin bases n <= 3000 of session 96 (314 bases) with twin members
r < 200,000 for the order-form reading; the 152 depth-0 and 147 depth >= 1 landings of sessions 95 and 96.
The order of u_n mod r is computed with no field: e = r - (D/r) (D = 36n^2 - 4), u^e = 1, and the order is cut
down from e prime by prime with the test V_m = 2 mod r.

## 3. Results

### Part 1: the kernel. PROVED (K58)

| Statement | Kernel name | Check |
|---|---|---|
| V_(n+d) V_n = V_(2n+d) + V_d | `lucV_prod` | |
| V_(3m) = V_m^3 - 3 V_m | `lucV_triple` | |
| T_k(X) = V_(3^k) | `level_lucas` | 0 exceptions, n = 1..10, k = 0..3 |
| V_m = u^m + u^(-m) in any field with u + 1/u = X | `lucV_field` | |
| V_m = 2 iff u^m = 1; ord(u) divides m iff q divides V_m - 2 | `lucV_two_iff`, `lucas_order_dvd` | 0 exceptions |
| w + 1/w = 1 iff ord(w) = 6; w + 1/w = -1 iff ord(w) = 3 (2, 3 invertible, w != 0) | `ord_six_iff`, `ord_three_iff` | |
| o / gcd(o, 3^k) = 3c iff o = c 3^(k+1) | `div_gcd_three` | |
| T_k(X) = w + 1/w with w = u^(3^k) | `level_field` | |
| T_k(X) - 1 = 0 iff ord(u) = 2 * 3^(k+1); T_k(X) + 1 = 0 iff ord(u) = 3^(k+1) (any field, 2 and 3 invertible) | `order_law_N_field`, `order_law_N'_field` | |
| a root u exists in the algebraic closure of Z/q; casts vanish exactly at multiples of q | `root_exists`, `closure_cast_zero`, `closure_small_ne` | |
| q divides N_k iff ord(u) = 2 * 3^(k+1); q divides N'_k iff ord(u) = 3^(k+1) (prime q >= 5) | `order_law_N`, `order_law_N'` | 0 exceptions on 136,280 triples |
| k = 0: q divides L iff ord(u) = 6; q divides R iff ord(u) = 3 | `order_law_zero` | |

Mechanism. The level orbit is the Lucas sequence read at the powers of 3, because T is the tripling map of
u + 1/u: T(u + 1/u) = u^3 + u^(-3). So T_k(X) = w + 1/w with w = u^(3^k). The number w + 1/w equals 1 exactly
when w is a root of w^2 - w + 1 (a primitive sixth root of unity) and equals -1 exactly when w^2 + w + 1 = 0 (a
primitive cube root); the characteristic must not be 2 or 3 for these to be exact. Raising u to the 3^k-th power
divides its order by gcd(ord u, 3^k); the quotient is 6 (or 3) exactly when ord u = 2 * 3^(k+1) (or 3^(k+1)),
because a smaller 3-part in the gcd would leave a factor 3 in both terms of the gcd.

Prior art: Lucas sequences and the rank of apparition (Lucas 1878, Lehmer 1930); V_(3m) = V_m^3 - 3 V_m is the
Dickson polynomial D_3; the order of u in F_q or F_(q^2) divides q - (D/q).

### Part 2: the classification over all levels. PROVED (K58)

- `level_row_classify`: q (prime, q >= 5) is a level row of base n at some level k >= 1 iff ord(u_n mod q) is
  2 * 3^j (side N) or 3^j (side N') with j >= 2; the level is k = j - 1.
- `level_once`: a prime is a level row at most once per base: one level and one side. Checked: 0 primes on the
  order-law range divide two level numbers. This contains K37's `orbit_coprime` (a row of X^2 - 1 is at level 0
  and divides no later level number).
- Written (2c): a level-k row has 3^(k+1) | q - 1 (u in F_q, (D/q) = 1) or 3^(k+1) | q + 1 (u outside F_q), since
  ord u divides q - (D/q). With K52 `level_own_column` this is 3^k | k_q, and with K53 `level_row_size`,
  |q| >= 6 * 3^k + 1, the size form of the level.

Reading. The order of u_n mod q depends on n only through 6n mod q. So "q is a level row of base n at some
level" is a condition on n modulo q alone, with no level index and no other row involved. Session 96 placed the
alignment condition in classes of n modulo |p| q; the depth-0 condition needs only the modulus of the landing row.

### Part 3: the climb in order form

3a, the depth-0 climb. PROVED as a rewrite (by `level_row_classify`): "some level row at some level k >= 1 is a twin
member above R" is exactly "some twin member r > R has ord(u_n mod r) in {3^j, 2 * 3^j : j >= 2}".

MEASURED (twin bases n <= 3000, 314 bases; twin members R < r < 200,000; one Lucas value V at 2 * 3^J per pair,
3^J the 3-part of r - (D/r), then the exact order):
- The j = 2 passes equal the level-1 twin rows below 200,000 (found by factoring T(6n) -+ 1) at every base: 0
  differences.
- 126 bases have a level-1 twin row (any size). 188 bases have none; 79 of these have a twin row at level >= 2
  below 200,000. So 205 of the 314 bases have a depth-0 landing at some level in this range.
- Passes by j: 68 at j = 2, then 58, 61, 33, 20, 12, 7 at j = 3..8 (191 at j >= 3).
- Instance: base 17 (L = 101, R = 103): the twin member 109 has ord(u_17 mod 109) = 54 = 2 * 3^3, so 109 divides
  T_2(102) - 1, a level-2 row and a depth-0 landing. Session 96's congruence instance with the pair (107, 109)
  needed n <= 18 at level 1 and had its least class at 40025; at level 2 the pair is reached from base 17 directly.
- Other instances: base 3, r = 2269, ord 2 * 3^3 (level 2, N); base 18, r = 4051, ord 3^4 (level 3, N');
  base 23, r = 1621, ord 3^3 (level 2, N'); base 3, r = 183709, ord 3^7 (level 6, N').

3b, the depth >= 1 walks. MEASURED: the start row of every one of the 147 depth >= 1 landings has ord(u_n) = 18
(leg N) or 9 (leg N'): 147 of 147, j = 2, level 1, as the order law requires.

FALSE AS STATED (pre-registered 3b): "the twin end of a depth >= 1 walk is never itself a level row". Instance:
base 2 (L = 11, R = 13), leg N', walk 1693 -> 19: the end 19 divides T(12) - 1 = 1691 = 19 * 89, and
ord(u_2 mod 19) = 18. On the 147 ends: 25 are level rows.
Counterpoint: all 25 are one-step walks from a level-1 row of one leg to a level-1 row of the other leg (15 from
N' to N, 10 from N to N'); 0 ends are level rows of their own leg; 0 ends are level rows at level >= 2.
Adjudication: the mechanism is a law, now in the kernel. `cross_arrow_N`, `cross_arrow_N'`: for a row p of
N = Y - 1 with -N = p* (1 - 6t) and any r = 1 - 6 k_r dividing 2 - p* (an arrow p -> r), r divides N' iff r divides
t; the mirror statement for a row of N'. Proof: Y + 1 = 12 t + (2 - p*)(1 - 6t), and r is prime to 12. This is
session 95's depth-0 alignment law (`align_depth0_N`, r = 2 - p*) for every divisor r of 2 - p*. So an arrow from
a row of one leg lands on a row of the other leg exactly when its end divides the start row's cofactor column t.
Checked on all 100 one-step walks: 0 exceptions. Those 25 ends are depth-0 landings of the other leg, reached a
second way. Corrected statement, MEASURED: no depth >= 1 end on the 147 is a level row of its own leg or a level
row at level >= 2 (0 of 147).

3c, what the order form fixes and what is free. The leg fixes the start row's order (18 or 9). The walk fixes,
by session 96, the end column, q, p* mod q, every v3 along the walk and the mirror point. The order of u_n at the
end r is r's own: v3(ord u_n mod r) over the 147 ends is 0 at 83, 1 at 28, 2 at 33 (the 25 cross-leg ends among
them), 3, 4 and 5 at one each; 3 divides the order at 64 ends. The walk transports a congruence on p* through the
arrows; it does not transport the order of u_n, which lives at each row separately.

## 4. Mechanism in one paragraph

A prime q sees the base only through 6n mod q, and inside F_q or F_(q^2) the number 6n is u + 1/u. The level
map T is the tripling u -> u^3. A row is at level k when tripling k times brings u to a primitive sixth root
(side N) or a primitive cube root (side N'). So the levels are the 3-adic layers of the order of u: order
2 * 3^(k+1) or 3^(k+1), each prime at one layer at most. A walk from a level row moves along arrows (2 - p* = q* s),
which carry the congruence class of the start number; the order of u_n at the end row is independent of it. The
cross arrow law is the one place where the two legs meet along an arrow: an arrow p -> r with r | t ends on the
other leg's level number.

## 5. The statement left. OPEN

Order form, no level index. For a twin base n (6n -+ 1 prime) let u_n be a root of z^2 - 6n z + 1. Call a prime p
a gate of n when ord(u_n mod p) is 3^j or 2 * 3^j with j >= 2. Statement: for every twin base n there is a gate p
of n and a walk of arrows (r -> q with q* dividing 2 - r*, every row above L) from p to a twin member above R;
the walk may be empty (p itself a twin member). Equivalently, the depth-0 part: some twin member r > R has 6n mod r
equal to zeta + 1/zeta for a root of unity zeta of order 3^j or 2 * 3^j (j >= 2), with zeta in F_r or F_(r^2).

Sharpened by this session:
- The gate condition is one condition on n modulo p (K58), for all levels at once.
- The depth-0 part holds at 205 of the 314 bases n <= 3000 with r < 200,000 (MEASURED), 79 of them only at
  levels >= 2, which factoring T_k(6n) could not reach.
- A walk does not carry the order of u_n; it carries the class of p* (K57) and, at a cross arrow, lands on the other
  leg exactly when the end divides t (K58 `cross_arrow_N`, `cross_arrow_N'`).

Next test (proposal only, not started): the tooth tree of a prime r. Statement: the classes x = 6n mod r at which r
is a gate are x = zeta + 1/zeta over the roots of unity of order 3^j or 2 * 3^j, 2 <= j <= J (3^J the 3-part of
r - 1 or r + 1, whichever 3 divides); T maps the classes at layer j onto the classes at layer j - 1, three to one
(zeta -> zeta^3), and x -> -x exchanges the sides N and N' at the same layer. Kernel the map, the three-to-one
preimage and the side mirror, and write the served base classes of r as a tree rooted at the level-0 classes
x = 1 and x = -1 of r.

## 6. Ledger

- KERNEL (K58, `LineSK58Order.lean`): `lucV_add_two`, `lucV_prod`, `lucV_triple`, `level_lucas`, `lucV_field`,
  `lucV_two_iff`, `lucas_order_dvd`, `ord_six_iff`, `ord_three_iff`, `div_gcd_three`, `level_field`,
  `order_law_N_field`, `order_law_N'_field`, `closure_cast_zero`, `closure_small_ne`, `root_exists`,
  `order_law_N`, `order_law_N'`, `order_law_zero`, `level_row_classify`, `level_once`, `cross_arrow_N`,
  `cross_arrow_N'`.
- WRITTEN ONLY: 2c (a level-k row has 3^(k+1) | q -+ 1, from ord u | q - (D/q)); the order form of the statement.
- COMPUTED: the order law on 136,280 triples, 0 exceptions; the Lucas bridge, 0 exceptions; one level per prime,
  0 exceptions; the order-form depth-0 reading on 314 bases (205 with a landing, 79 only at levels >= 2); 147 of
  147 start rows at order 18 or 9; 25 cross-leg ends, 100 one-step walks under `cross_arrow`, 0 exceptions.
- FALSE AS STATED: 3b, "a depth >= 1 end is never a level row" (instance base 2, 1693 -> 19); the 3a prediction
  "passes at j >= 3 are fewer than at j = 2" (191 against 68; each single layer j >= 3 has fewer passes than j = 2,
  so the prediction holds layer by layer and fails summed over the seven layers).
- OPEN: the statement of section 5; next test the tooth tree of a prime r.

## 7. Scorecard

| Pre-registered | Outcome |
|---|---|
| 1a Dickson, PROVED | PROVED (`lucV_prod`, `lucV_triple`, `level_lucas`) |
| 1b Lucas bridge, PROVED | PROVED (`lucV_field`, `lucV_two_iff`, `lucas_order_dvd`) |
| 1c the w-step, PROVED | PROVED (`ord_six_iff`, `ord_three_iff`) |
| 1d order law, PROVED; F1 reproduced with 0 exceptions | PROVED (`order_law_N`, `order_law_N'`, `order_law_zero`); 0 exceptions |
| 2a classification, PROVED | PROVED (`level_row_classify`) |
| 2b at most once, PROVED | PROVED (`level_once`) |
| 2c 3^(k+1) divides q - 1 or q + 1 | written |
| 3a rewrite PROVED; j = 2 passes equal the level-1 twin rows below the bound | PROVED; 0 differences |
| 3a passes at j >= 3 fewer than at j = 2 | FALSE AS STATED (191 against 68) |
| 3b start rows at order 18 / 9 | 147 of 147 |
| 3b ends never level rows | FALSE AS STATED (25 of 147, all cross-leg level-1 rows; adjudicated by `cross_arrow`) |
| 3c ends' 3-parts show no fixed value | holds (v3 from 0 to 5) |
