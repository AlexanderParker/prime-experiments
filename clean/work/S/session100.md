# Session 100, line S: the gate law in the twin pair's own column

Parent: session 99 (the transfer law at every level, the tree as one orbit, every hold a split of the level pair's
column; K60). Spawned by the peer's brief for this session: in the pair's own column each member of a twin pair tests
a base by two conditions, a quadratic sign and a power condition, and the two members are mirrors of each other. This
session puts that law in the kernel, writes the depth-0 climb as a condition across twin pairs, and writes exactly
what a base that fails it must satisfy.

Correction to session 99 (from the peer's check). The line "every hold is a split of m_k or -m_k, MEASURED 259 of
259" is an identity: K55's `cplus_spec` applied to any prime dividing N_k or N'_k. The 259 cases were a check of the
script, not a measurement. Session 99's ledger is corrected to read PROVED (K55 `cplus_spec`), identity.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, L = X - 1, R = X + 1. For a prime q >= 5, u = u_n is a root of z^2 - Xz + 1 in the
algebraic closure of Z/q; its discriminant is X^2 - 4 = 4(9n^2 - 1) = 4(3n - 1)(3n + 1). "q is a gate of n": q divides
N_k or N'_k for some k >= 1. e(q) = v3(q^2 - 1). Twin pair at column M: lower member 6M - 1 (column M), upper member
6M + 1 (column -M); both have e = 1 + v3(M) (K59 `pair_depth`). D(M) = M / 3^v3(M), so 6M = 2 * 3^e * D.
chi_q = Legendre symbol ((9n^2 - 1)/q) = ((X^2 - 4)/q).

### Part A: the gate law (kernel)

A1 (the power test). For a prime q >= 5 that divides none of X - 2, X - 1, X + 1, X + 2: q is a gate of n iff
u^(2 * 3^e) = 1, where 3^e is the exact power of 3 in q^2 - 1. Above R (q > X + 2, X >= 6) the four non-divisibilities
hold. Decided by K52..K60? In parts: K58 `level_row_classify` (gate iff ord u = 3^j or 2 * 3^j, j >= 2) and K59
`gate_depth` (3^(k+1) divides q -+ 1). New: the exclusion of the orders 1, 2, 3, 6 (the classes X = 2, -2, -1, 1) and
the packaging as one power test. Prediction: PROVED (kernel).

A2 (the character split). With q not dividing X^2 - 4: u^q = u iff X^2 - 4 is a square mod q (u lies in Z/q). Mechanism:
s = 2u - X has s^2 = X^2 - 4 and s^q = 2u^q - X, and Euler's criterion. Decided? No (K59 `frob_root` gives only
u^q = u or 1/u). Prediction: PROVED (kernel).

A3 (the sign law, every prime). If q divides some N_k or N'_k (any k >= 0), then u^q = u iff q = 1 mod 3; with A2,
X^2 - 4 is a square mod q iff q = 1 mod 3; equivalently (-3 (9n^2 - 1) / q) = +1. Mechanism: 3 divides ord u, and 3
divides exactly one of q - 1, q + 1. So the lower member 6M - 1 (= 2 mod 3) can be a gate only with chi = -1 (u in the
norm-1 torus) and the upper member 6M + 1 only with chi = +1 (u in (Z/q)^*): the peer's H1, for every prime row, not
only twin members. Prediction: PROVED (kernel); check 0 exceptions.

A4 (the D-th power form). In a finite cyclic group of order A * D, u^A = 1 iff u is a D-th power. Applied with
A = 2 * 3^e and the group of order 6M (the torus for the lower member, (Z/q)^* for the upper), the power test of A1
reads "u is a D(M)-th power". Prediction: the cyclic-group lemma PROVED (kernel); its application to the two groups
WRITTEN (the torus is cyclic: prior art).

A5 (D = 1). M = 3^i: the lower member 6 * 3^i - 1 is a gate of n iff chi = -1; the upper member 6 * 3^i + 1 iff
chi = +1 (with the four non-divisibilities and q not dividing X^2 - 4). Prediction: PROVED (kernel).

A6 (the zero class). If q divides X then q divides T^k(X) for every k, so q divides no level number of n, at any
level, and q does not divide L or R. Prediction: PROVED (kernel). Above R the class X = 0 never occurs (q > X).

### Part B: the mirror as one condition on n (written)

B1. In the pair coordinate y = n/M (X = y mod 6M - 1, X = -y mod 6M + 1, session 98), the discriminant is
y^2 - 4 at both members and the power test reads C_(2 * 3^e)(y) = 2 at both members (the exponent is even, so -y and y
give the same value). The pair's test is one statement in (n, M): both members test the same rational number y against
the same polynomial C_(2 * 3^e)(y) - 2, and the sign law A3 asks for opposite quadratic signs of y^2 - 4: -1 at
6M - 1 and +1 at 6M + 1.
B2. The base's own neighbours: 9n^2 - 1 = (3n - 1)(3n + 1) with 2(3n - 1) = L - 1 and 2(3n + 1) = R + 1; also
X^2 - 4 = LR - 3.
B3. With session 99's offset form: 6n = C_b(s_q) mod q with v3(b) <= e - 2; the sign of A3 is the statement that the
spine's u lies in the group of order 6M.

### Part C: the converging step

C1 (the failing base, exact). A twin base n fails the depth-0 climb iff for every twin pair M with 3 | M and
6M - 1 > R: (chi_(6M-1) = +1 or u_n is not a D(M)-th power in the torus of 6M - 1) and (chi_(6M+1) = -1 or u_n is
not a D(M)-th power in (Z/(6M+1))^*). Equivalently, by A1: for every such M, neither member divides
C_(2 * 3^e)(6n) - 2.
C2 (prediction, the mechanism). D = 1 pairs (M = 3^i with both members prime) are the only pairs where the sign alone
decides; I predict at most 2 such pairs below 200000 (M = 3; perhaps none more), so they force nothing for bases above
them. For D > 1 the power test is a condition of index D on u_n in a cyclic group, independent of the sign. Reciprocity
makes chi_(6M -+ 1) a periodic function of M for fixed n, with period dividing 4(9n^2 - 1): the base's neighbours
3n -+ 1 act as gears on the column line of the pairs. Prediction: period check 0 exceptions on the 314 twin bases with
M up to 20000.
C3 (depth 1). A walk p -> r (r | p* - 2, r a twin member) adds a gate test at p of the same shape (power test at p,
sign law at p) and an arrow condition that does not involve n. Written.
C4 (measure). On the 314 twin bases n <= 3000 and the twin pairs with 6M + 1 < 200000 above R: the gate law A1, the sign
law A3 and the D = 1 law: 0 exceptions predicted. The 144 bases with no hold in range (session 97: 170 with a pass):
predicted that at every member above R one of the two conditions fails, with the sign passing at about half of the
members and the power test failing at all of those.

Scorecard.

| Item | Prediction | Result |
|---|---|---|
| A1 power test | PROVED | PROVED (`small_order_exclude`, `gate_iff_pow`, `above_R_clear`); 0 exceptions in 224,194 tests |
| A2 character split | PROVED | PROVED (`split_iff_square`) |
| A3 sign law, every prime row | PROVED, 0 exceptions | PROVED (`gate_split_mod3`, `gate_character`, `lower_gate_sign`, `upper_gate_sign`); 0 exceptions on 1982 rows |
| A4 D-th power form | lemma PROVED, application WRITTEN | PROVED (`cyclic_dpow`); application WRITTEN |
| A5 D = 1 | PROVED | PROVED (`pair_D1_lower`, `pair_D1_upper`); 0 exceptions |
| A6 zero class | PROVED | PROVED (`zero_class_block`) |
| C2 D = 1 twin pairs below 200000 | at most 2 | 1 (M = 3) |
| C2 period of the sign in M divides 4(9n^2 - 1) | 0 exceptions | 0 exceptions; least period d/gcd(d, 6), d the discriminant of Q(sqrt(9n^2 - 1)) |
| C4 laws on the range | 0 exceptions | 0 exceptions in 419,144 member tests |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK61Sign.lean`, importing `LineSK60Transfer`; 16 theorems, built alone on one
  thread, exit 0, empty log. Audit `session100_axioms.txt`: 802 theorems in 64 files, 0 sorryAx; all 16 K61 theorems
  rest on propext, Classical.choice and Quot.sound. Build and audit passed LEAN_PATH from `lake env` to lean directly,
  as in sessions 98 and 99 (the plain `lake env lean` still starts lean with an empty search path on this machine).
- Script `session100.py`, output `session100_out.txt`. Ranges: the sign law on the level rows (any level) of bases
  n <= 200 among primes 5 <= q < 5000; the power test on every prime X + 2 < q < 10000 for bases n <= 200; the twin
  bases n <= 3000 (314) against the members of the 717 twin pairs with 3 | M, 6M + 1 < 200000, above R; the D = 1
  members below 200000; the period of the sign for the twin bases with 4(9n^2 - 1) < 20000.

## 3. Results

### Part A: the gate law

Kernel (K61):
- `int_pow_card`, `u_ne_pm_one`, `pow_frob_split`, `pow_frob_torus`: integer classes are fixed by the q-th power;
  q not dividing X -+ 2 gives u != +-1; u^q = u iff u^(q-1) = 1; u^q = 1/u gives u^(q+1) = 1.
- `small_order_exclude`: with q dividing none of X - 2, X - 1, X + 1, X + 2, an order dividing 2 * 3^e is 3^j or
  2 * 3^j with j >= 2. The excluded orders 1, 2, 3, 6 are the classes X = 2, -2, -1, 1 (K58 `order_law_zero` for 3, 6).
- `gate_iff_pow` (A1): with the four non-divisibilities and 3^e the exact power of 3 in q^2 - 1, q is a gate of the
  base X iff u^(2 * 3^e) = 1. Forward through K59 `gate_depth` (the level is at most e - 1) and K58's order law;
  backward through `small_order_exclude` and K58 `level_row_classify`.
- `above_R_clear`: for X >= 6 and q > X + 2 the four non-divisibilities and q not dividing X^2 - 4 hold.
- `split_iff_square` (A2): with q not dividing X^2 - 4, u^q = u iff X^2 - 4 is a square mod q. Mechanism: s = 2u - X has
  s^2 = X^2 - 4 and s^q = 2u^q - X (the q-th power is additive and fixes 2 and X), so u^q = u iff s^(q-1) = 1 iff
  (X^2 - 4)^((q-1)/2) = 1 in Z/q, which is Euler's criterion.
- `gate_split_mod3`, `gate_character` (A3): if q divides any level number of the base (any level k >= 0), then
  u^q = u iff q = 1 mod 3, and X^2 - 4 is a square mod q iff q = 1 mod 3. Mechanism: 3 divides ord u at every level,
  ord u divides q - 1 (u^q = u) or q + 1 (u^q = 1/u), and 3 divides exactly one of them.
- `lower_gate_sign`, `upper_gate_sign`: a level row 6M - 1 has X^2 - 4 a non-square (u in the norm-1 torus of order
  6M); a level row 6M + 1 has X^2 - 4 a square (u in (Z/q)^* of order 6M). This is the peer's H1, for every prime row
  of every level number, twin or not. With (-3/q) = (q/3) (prior art: quadratic reciprocity at 3) the law reads
  ((-3)(9n^2 - 1) / q) = +1 at every prime row: 3 - 27n^2 is a square modulo every prime that divides a level number of
  n.
- `cyclic_dpow` (A4): in a finite cyclic group of order A * D, u^A = 1 iff u is a D-th power.
- `pair_D1_lower`, `pair_D1_upper` (A5): for M = 3^i the gate is decided by the sign alone: 6 * 3^i - 1 is a gate iff
  X^2 - 4 is a non-square, 6 * 3^i + 1 iff it is a square (with the non-divisibilities).
- `zero_class_block` (A6): q | X gives q not dividing T^k(X) -+ 1 at every level k: the class X = 0 is a non-gate class
  at every prime. A prime above R never divides X.

Checks: sign law on 1982 level rows of bases n <= 200 (primes below 5000, every level): 0 exceptions. Power test on
224,194 (base, prime) tests above R: 0 exceptions. On the twin bases: 419,144 member tests, gate iff power test with
0 exceptions, and the power test never passes with the wrong sign (0), as A3 requires. D = 1 members (prime
6 * 3^i -+ 1 below 200000: 17, 19, 53, 163, 487, 1459, 4373, 13121, 39367) against all twin bases below them: the sign
decides with 0 exceptions. The peer's H1, H2 and H3 are confirmed; H2 is sharper than stated: above R the power test
alone decides, and the sign is a consequence of it (A3).

Written (A4 applied). The lower member q = 6M - 1 carries u in the norm-1 torus of F_(q^2), cyclic of order q + 1 = 6M;
the upper member carries u in (Z/q)^*, cyclic of order q - 1 = 6M (prior art: finite subgroups of a field's units are
cyclic). With 6M = 2 * 3^e * D(M), `cyclic_dpow` turns the power test into: u_n is a D(M)-th power in that group. Both
members use the same exponent D(M).

### Part B: the mirror as one condition on n (written)

B1. In the pair coordinate y = n/M (X = y mod 6M - 1, X = -y mod 6M + 1, session 98) both members test the same number:
the discriminant X^2 - 4 becomes y^2 - 4 at both (X = +-y), and the power test
C_(2 * 3^e)(X) = 2 becomes C_(2 * 3^e)(y) = 2 at both, because C_(2 * 3^e) is even. The pair's test on n is one
statement: 6M - 1 and 6M + 1 both read y against the polynomial C_(2 * 3^e)(y) - 2 and the discriminant y^2 - 4, and
the sign law asks for opposite quadratic signs of y^2 - 4: -1 at 6M - 1 and +1 at 6M + 1. Only the sign is mirrored;
the power test is the same equation at both members.
B2. The base's own neighbours: X^2 - 4 = 4(3n - 1)(3n + 1) with 2(3n - 1) = L - 1 and 2(3n + 1) = R + 1; also
X^2 - 4 = LR - 3. And u_n = 3n + sqrt(9n^2 - 1) is the Pell unit of 9n^2 - 1: (3n)^2 - (9n^2 - 1) * 1^2 = 1. So the
power test at a member q asks whether the Pell unit of the base's neighbour product is a D(M)-th power modulo q.
B3. With session 99's transfer: by A4, q holds n iff 6n = C_(D(M))(z) mod q for a class z of the group of order 6M
(the u of z is w, the u of 6n is w^D): the bases a member holds are the C_D-transfers, read mod q, of the classes of
its 6M-group. In session 99's offset form, 6n = C_b(s_q) with v3(b) <= e - 2: the D-th power condition is that u_n
lies in the subgroup generated by the spine's u, the subgroup of order 2 * 3^e inside the 6M-group.

### Part C: the converging step

C1 (the failing base, exact). A twin base n fails the depth-0 climb iff for every twin pair M with 3 | M and
6M - 1 > R, neither member divides C_(2 * 3^e)(6n) - 2 (e = 1 + v3(M)); equivalently, at each such member the Pell unit
u_n is not a D(M)-th power in the cyclic group of order 6M. The sign condition (chi = -1 at 6M - 1, +1 at 6M + 1) is a
consequence of a pass, so it never decides alone except at D = 1.

C2 (what the measured range shows).

| Count (twin bases n <= 3000, members of twin pairs above R with 3 | M, 6M + 1 < 200000) | Value |
|---|---|---|
| twin pairs with 3 dividing M | 717 |
| twin pairs with D(M) = 1 | 1 (M = 3) |
| bases with no hold in range | 144 |
| member tests at those bases | 189,964 |
| of them with the sign passing | 94,889 |
| of them with the power test passing | 0 |

The D = 1 pairs (sign only) are M = 3^i with 6 * 3^i -+ 1 both prime: below 200000 only M = 3, (17, 19). They act only
on bases n < 3; the sign mechanism alone forces nothing above them.

Reciprocity (written; prior art: quadratic reciprocity). For fixed n, chi_(6M -+ 1)(9n^2 - 1) is a Dirichlet character
of 6M -+ 1 with modulus the discriminant d of Q(sqrt(9n^2 - 1)); as a function of the column M it is periodic with least
period d/gcd(d, 6) (checked: n = 1: 4; n = 2: 70; n = 3: 5; n = 5: 28; n = 7: 220; 0 exceptions for the full period
4(9n^2 - 1)). The gears of this tooth pattern on the column line are the prime factors of 3n - 1 and 3n + 1, the base's
own neighbours. It passes on half the residues of M (94,889 of 189,964 at the failing bases).

The power test is the deciding condition: at the failing bases it passes at none of the 94,889 members whose sign
passes. In field terms it asks for the Frobenius of q in the field Q(sqrt(9n^2 - 1), zeta_(6M), u_n^(1/D)) to fall in a
fixed set (prior art: Kummer theory and Chebotarev; Artin's question on units). For a fixed n and a fixed D the members
q that pass form a Frobenius set of that field; the twin condition on 6M -+ 1 and the dependence of D on M are what tie
the sets together.

C3 (depth 1, written). A walk p -> r (r | p* - 2, r a twin member above R) asks: p is a gate of n (the power test at p,
with its exponent 2 * 3^(e(p)) and the sign law at p) and r divides p* - 2, a condition between the rows that does not
involve n. So depth 1 adds one condition of the same shape at p and one arrow condition with no n in it; the K56/K57
alignment laws turn the arrow into a condition on the cofactor column t of p (r | t on the other leg), again with no
new condition on n mod r.

C4 (the blocking object, exact). The object that would block the climb for a twin base n: at every twin member q above R
with 3 dividing its column, the class 6n mod q lies outside the 3^e - 3 gate classes (equivalently u_n is not a
D(M)-th power in the 6M-group), and every gate p of n above R opens only walks that end at rows that are not twin
members above R. The laws K52 to K61 constrain each member through 6n mod q alone (K58, K61), tie members of one pair
through one integer (K59 pair form) and tie bases through C_a (K60); none of them relates the power tests at two
different twin pairs. The one universal non-gate class, X = 0 (A6), is available only at primes dividing n, hence only
below R. The 144 bases of the range realise this object up to 200000.

## 4. Mechanism in one paragraph

Above R a prime q is a gate of base n exactly when u_n^(2 * 3^e(q)) = 1: the orders 1, 2, 3, 6 are the classes
X = +-2, +-1, which a prime above R cannot meet. The q-th power map fixes u or inverts it; since every level row has 3
dividing ord u and 3 divides exactly one of q - 1, q + 1, a row q = 1 mod 3 carries u in Z/q (discriminant a square)
and a row q = 2 mod 3 carries u in the norm-1 torus (a non-square). For a twin pair the lower member is the torus case
and the upper member the split case, each with a cyclic group of the same order 6M, and the gate test is the same
equation C_(2 * 3^e)(y) = 2 at both members in the pair coordinate: u_n, the Pell unit of (3n - 1)(3n + 1), must be a
D(M)-th power there. The sign of the discriminant is mirrored between the members and is a periodic tooth pattern in M
geared by 3n -+ 1; the power condition decides.

## 5. The statement left. OPEN

Statement (the power-test form of the climb). For every twin base n there is a twin pair M > n with 3 | M at which one
member q = 6M -+ 1 satisfies C_(2 * 3^(1 + v3(M)))(6n) = 2 mod q (u_n a D(M)-th power in the 6M-group of q), or a gate p
of n above R from which a walk of arrows reaches a twin member above R.

Where it stopped: the sign half is mirrored and periodic in M; the power half is a D(M)-th power condition on the Pell
unit u_n at q, and no law of K52 to K61 ties the power conditions at two different pairs. The blocking object is C4.

Next test (proposal). The power test as a transfer (B3): q holds n iff 6n = C_D(z) mod q for a class z of the
6M-group. Take the tied bases n' of sessions 98-99 (n itself, the level pairs m_k, the transfers C_a(6n)/6) and ask
whether C_(D(M))(6n') = 6n mod q is forced for some member above R by a polynomial identity between C_D and the level
walk T^k = C_(3^k): kernel the class form, and measure on the 314 bases at which members the identity places 6n in the
image of C_(D(M)).

## 6. Ledger

| Statement | Status |
|---|---|
| above R: gate iff u^(2 * 3^e) = 1 | PROVED (`gate_iff_pow`, `small_order_exclude`, `above_R_clear`) |
| u^q = u iff X^2 - 4 is a square mod q | PROVED (`split_iff_square`) |
| every prime level row: X^2 - 4 a square iff q = 1 mod 3 | PROVED (`gate_split_mod3`, `gate_character`) |
| lower member needs a non-square, upper member a square | PROVED (`lower_gate_sign`, `upper_gate_sign`) |
| cyclic group: u^A = 1 iff u is a D-th power | PROVED (`cyclic_dpow`); applied to the 6M-groups WRITTEN |
| D = 1: the sign alone decides | PROVED (`pair_D1_lower`, `pair_D1_upper`) |
| the zero class blocks every prime dividing n | PROVED (`zero_class_block`) |
| the pair's test is one equation in y = n/M with mirrored sign | WRITTEN |
| u_n is the Pell unit of 9n^2 - 1 | WRITTEN |
| the sign is periodic in M with least period d/gcd(d, 6) | WRITTEN (quadratic reciprocity); MEASURED on 10 bases, 0 exceptions |
| depth 1 adds a condition of the same shape at p and an arrow condition with no n | WRITTEN |
| the blocking object | WRITTEN (C4); realised in range by 144 of 314 bases up to 200000 |
| the climb in power-test form | OPEN (section 5) |

No pre-registered prediction was refuted. Session 99's split law is corrected to an identity (see the top of this
file).
