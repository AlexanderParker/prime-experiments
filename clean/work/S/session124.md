# Session 124, line S: the certificate regime, where the tower decides primality

Parent: session 123 (the return law along one tower, K84; stop object: the row set of a level of one base read mod a
fixed prime). The brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 0. Points for the record from the session-123 check

- `return_no_row` (K84) is decided by K59 `gate_depth`. A row of level e + r has 3^(e+r+1) dividing q - 1 or q + 1. But
  q -+ 1 divides 3^e (3^P - 1), and 3 does not divide 3^P - 1. So it is C9 read with the depth. C15 stands for the return
  itself (`tower_return`, `tower_period`, `hand_return`, `slot_return`).
- Prior art for the return law: Qureshi and Panario, "The Graph Structure of Chebyshev Polynomials over Finite
  Fields and Applications" (arXiv 1803.06539). It describes the whole functional graph of the Chebyshev (Dickson) maps
  over finite fields. L84.4 (the exact least depth and least period) stays MEASURED and is not taken to the kernel.

## 1. Pre-registration (written before the kernel file and before any computation)

Notation. The floor of level k is F_k = 2 * 3^(k+1) - 1 = 6 * 3^k - 1. A leg of level k of a base n is
T^k(6n) - 1 or T^k(6n) + 1. For m coprime to 6 with |m| > 1, depth(m) is the largest level at which m divides a leg
of some base. A prime p is shallow at level j if v_3(p^2 - 1) <= j, and deep at level j if v_3(p^2 - 1) >= j + 1.

### 1.1 Theory

- A prime q dividing a leg of level k has 3^(k+1) | q -+ 1 (K59 `gate_depth`). It is odd, because the leg is -+1 mod 6
  (K74 `six_tower`). So 2 * 3^(k+1) | q -+ 1 and q >= F_k.
- So a divisor m of a leg with 1 < |m| < F_k^2 has one prime factor counted with multiplicity: m is +-prime.
- Conversely, a prime p >= 5 with 3^(k+1) | p - eps (eps = +-1) carries an element u of order 3^(k+1) (a root of unity
  in the closure of F_p, on the torus of order p - eps). Its trace X is an integer mod p (K70 `torus_trace_int`), and
  T^k(X) is the trace of a primitive cube root of unity, which is -1. Since 6 is a unit mod p, X = 6n mod p for some n.
- So depth(p) = v_3(p^2 - 1) - 1.
- For composite m: a level-k leg is u^(-3^k) Phi_3(u^(3^k)) or u^(-3^k) Phi_6(u^(3^k)). Its roots in X are
  zeta + 1/zeta, 3^k distinct values mod p for p prime to 6. They are simple, so they lift to every power of p
  (Hensel). n is then chosen mod each prime power by CRT. So depth(m) = min over primes p | m of (v_3(p^2 - 1) - 1).
- The divisors of a level-k leg all satisfy m = +-1 mod 3^(k+1): their prime factors do, and the classes +-1 form a
  group. So for a column member m = 1 - 6y or 1 + 6y, depth(m) <= v_3(y). This holds for every member, prime or not:
  the two members share the number 6y.

### 1.2 The statements, with the kernel status first

- D1. Every integer m dividing a leg of level k of some base, with 1 < |m| < F_k^2, is prime.
  - Kernel status: not decided by K50-K84. `col_floor`, `leg_floor` (K83) take a prime row; `gate_depth` (K59) is the
    per-prime step.
  - Prediction: holds; to be PROVED (`regime_prime`).
- D2. If y != 0, 1 - 6y divides a level-k leg of a base n with |1 - 6y| < F_k^2, and 1 + 6y divides a level-k' leg of a
  base n' with |1 + 6y| < F_k'^2, then |y| is a twin base.
  - Kernel status: not decided.
  - Prediction: holds; to be PROVED (`twin_cert`).
- D3. depth(m) = min over p | m of (v_3(p^2 - 1) - 1).
  - Kernel status: the upper bound for each prime factor is `gate_depth`; nothing else.
  - Prediction: the upper bound for every m in column form (depth(1 - 6y) <= v_3(y), no primality) and the prime case
    of the lower bound are PROVED (`leg_class`, `leg_column`, `deep_row`). The composite lower bound (Hensel and CRT)
    stays WRITTEN, checked exactly on every member of part 3: m divides a leg of level depth(m) of some base and no leg
    of level depth(m) + 1; 0 exceptions.
- D4 as stated: for y != 0 with 3^j | y and 6|y| + 1 < F_j^2, |y| is a twin base exactly when both members have depth j.
  - Kernel status: not decided.
  - Prediction: FALSE AS STATED. A twin member has depth v_3(y), which exceeds j when 3^(j+1) | y. Predicted refuting
    instance: j = 1, y = 18 (members 107, 109, both of depth 2; 6 * 18 + 1 = 109 < 289). Also y = 45 at j = 1.
  - Corrected D4': under the same hypotheses, |y| is a twin base iff both members have depth >= j, iff both have depth
    v_3(y). To be PROVED (`regime_twin_iff`).
- The box in the regime: `certFree n` (for every K, a level k >= K with a column y != 0, |1 -+ 6y| < F_k^2, 1 - 6y
  dividing a level-k leg of n, and 1 + 6y dividing a level-k leg of some base). It carries no prime in its hypotheses.
  - Prediction: certFree n implies levelFree n (F2). certRow n k is equivalent to a prime-slot row of level k of n with
    both members below F_k^2 (`cert_iff`). So certFree is F2 restricted to rows inside the square of the floor. F2 does
    not give it.

### 1.3 Part 2: the rows of one base along the levels

- Bound: q < 10^8, levels k = 1..12, bases n = 1, 2, 3.
- Every prime q < 10^8 with q = +-1 mod 2 * 3^(k+1) is tested by iterating T mod q (int64; products below 10^16).
- How many rows the scan can return. A prime q with 3^(k+1) | q -+ 1 is a row of level k of a given base when the trace
  6n mod q has order 3^(k+1) or 2 * 3^(k+1). That is 2 * 3^k of the q traces. Summed over the primes q = +-1 mod
  2 * 3^(k+1) in [F_k, 10^8], this is about 2 (ln ln 10^8 - ln ln F_k) rows per level and base:
  3.74, 3.07, 2.57, 2.18, 1.86, 1.57, 1.33, 1.11, 0.91, 0.73, 0.57, 0.41 for k = 1..12, about 20 per base, about 60 in
  all.
- Prime-slot rows: the slot is 1 mod 6 and twin-compatible, so it is prime with chance about 2.64 / ln q. That gives
  about 5.7 per base, about 17 in all.
- Refutation of the count: total rows outside [37, 83], or prime-slot rows outside [5, 29] (3 sd of a Poisson count).
- What such a sample can show: each row is listed exactly; the structural laws can be checked row by row with 0
  exceptions allowed. Those laws are:
  - every row q* = 1 - 6y has 3^k | y;
  - the slot is 1 mod 2 * 3^(k+1);
  - depth(slot) <= v_3(y);
  - a prime slot has depth v_3(y) >= k;
  - inside the regime of level k (|slot| < F_k^2), the slot is prime iff depth(slot) >= k.
- What it cannot show: with at most four rows per level and base, it cannot test a class distribution mod d, a share
  per level, or a trend in k. No class test is run.

### 1.4 Part 3: the depth pair of a column

- Columns: j = 1..4, every y > 0 with 3^j | y and 6y + 1 < F_j^2. That is y <= 47, 467, 4319, 39203: 15, 51, 159 and
  483 columns.
- Pre-registered for every member m:
  - depth(m) <= v_3(y);
  - a prime member has depth v_3(y);
  - a composite member has depth < j, and its least prime factor is below F_j, so it is shallow (every prime below F_j
    is shallow).
- For every column: twin iff both depths >= j iff both depths = v_3(y).
- The depth pairs of the columns that are not twin must be (v_3(y), d) or (d, v_3(y)) with d < j, or (d1, d2) with both
  below j. No pair has both entries >= j.
- Refutation: any exception.

### 1.5 Scorecard

| # | Statement | Prediction | Result |
|---|---|---|---|
| D1 | regime divisors are prime | PROVED | PROVED (`regime_prime`) |
| D2 | twin certificate | PROVED | PROVED (`twin_cert`) |
| D3 | depth from the prime factors | bound and prime case PROVED; composite case WRITTEN, 0 exceptions | bound PROVED (`leg_class`, `leg_column`), prime case PROVED (`deep_row`, `deep_member`); composite case WRITTEN, exact check on 1416 members, 0 exceptions |
| D4 | twin iff both depths = j | FALSE AS STATED at y = 18, j = 1 | FALSE AS STATED: y = 18, j = 1 (107, 109, depths 2, 2); 17 such columns |
| D4' | twin iff both depths >= j (= v_3(y)) | PROVED | PROVED (`regime_twin_iff`); 708 columns, 0 exceptions |
| B | certFree n gives levelFree n; certRow = regime prime-slot row | PROVED | PROVED (`cert_level`, `cert_iff`) |
| P2 | rows of n = 1, 2, 3, k = 1..12, q < 10^8 | about 60 rows, about 17 prime slots; structural laws 0 exceptions | 52 rows, 10 prime slots (both inside the bands); 0 exceptions |
| P3 | depth pairs, j = 1..4 | 0 exceptions to 1.4 | 0 exceptions on all six checks |

## 2. Results

### 2.1 Part 1: the certificate (LineSK85Regime, 14 theorems and 2 defs; built clean on the first run; audit 1071 lines, 0 errors)

Mechanism. The tower makes every leg of level k equal to -+1 mod 2 * 3^(k+1) (K74 `six_tower`, K83 `tower_three`).
Every prime q in a leg carries the root u of order 3^(k+1) or 2 * 3^(k+1). So q = +-1 mod 2 * 3^(k+1) (K59
`gate_depth`), and q >= F_k = 6 * 3^k - 1. Two such primes already exceed F_k^2. Below the square of the floor, a
divisor of a leg has room for one prime only. That is the certificate: the tower supplies the factored part 2 * 3^(k+1)
of q -+ 1, and its size exceeds the square root of the number certified.

Kernel statements (`LineSK85Regime`):
- `prime_five`, `prime_floor`: a prime dividing a level-k leg is >= 5 and >= F_k.
- `regime_prime` (D1): m | a level-k leg and 1 < |m| < F_k^2 give Prime m.
- `member_gt`, `twin_cert` (D2): 1 - 6y | a level-k leg of n below F_k^2 and 1 + 6y | a level-k' leg of n' below
  F_k'^2 (y != 0) give `twinBase |y|`. No prime, no shared base, no shared level.
- `unit_class`: if every prime factor of N is +-1 mod M, so is N.
- `leg_class`: every divisor of a level-k leg is +-1 mod 3^(k+1).
- `leg_column`: if 1 - 6y divides a level-k leg, then 3^k | y. There is no primality hypothesis; this is the general
  form of K83 `int_row_column`.
- `deep_row`: a prime q >= 5 with 3^(k+1) | q - eps divides T^k(6n) + 1 for some n. Construction: a primitive
  3^(k+1)-th root s in the closure of F_q; its trace is an integer X (K70 `torus_trace_int`); s^(3^k) is a primitive cube
  root, so T^k(X) = -1 mod q; 6 is a unit mod q, so X = 6n mod q.
- `deep_member`: a prime 1 + 6y with 3^k | y divides T^k(6n) + 1 for some n.
- `regime_twin_iff` (D4'): for y != 0, 3^k | y and both members below F_k^2: both members prime iff both divide level-k
  legs of some bases.
- `certRow`, `certFree`, `cert_slot`, `cert_level`, `cert_iff`: the box in the regime (2.4).

D3, the depth of an integer m coprime to 6 with |m| > 1: depth(m) = min over primes p | m of (v_3(p^2 - 1) - 1).
- The upper bound is in the kernel (`leg_class`: the divisors of a level-k leg are +-1 mod 3^(k+1); each prime factor
  by `gate_depth`).
- The prime case of the lower bound is in the kernel (`deep_row`).
- The composite case is WRITTEN. The level-k legs, as polynomials in X, are u^(-3^k) Phi_3(u^(3^k)) and
  u^(-3^k) Phi_6(u^(3^k)). Their roots X = zeta + 1/zeta are 3^k distinct values mod every p prime to 6, so they are
  simple and lift to every p^a (Hensel). One n is then chosen by CRT over the prime powers of m. Checked exactly on all
  1416 members of part 3: over every residue X mod m, m divides a leg at level depth(m) and at no level up to
  v_3(y) + 1 above it; 0 exceptions.

### 2.2 Part 3: the depth pair of a column (session124b.py, session124b_out.txt; 708 columns printed in full)

| j | columns | twin | non-twin pairs with both depths >= j |
|---|---|---|---|
| 1 | 15 | 6 | 0 |
| 2 | 51 | 8 | 0 |
| 3 | 159 | 14 | 0 |
| 4 | 483 | 26 | 0 |

The depth pairs of the non-twin columns, (depth(6y - 1), depth(6y + 1)):
- j = 1: (0, 0) 2, (0, 1) 2, (0, 3) 1, (1, 0) 3, (2, 0) 1.
- j = 2: (0, 0) 13, (0, 2) 9, (0, 3) 3, (0, 4) 1, (0, 5) 1, (1, 0) 3, (1, 2) 1, (2, 0) 6, (2, 1) 3, (3, 0) 2, (4, 0) 1.
- j = 3 and j = 4: in the output file.
Every non-twin pair is (v_3(y), d) or (d, v_3(y)) with d < j, or has both entries below j.

Checks, 0 exceptions each:
- depth <= v_3(y) for every member;
- a prime member has depth v_3(y);
- a composite member has depth < j;
- its least prime factor is below F_j;
- twin iff both depths >= j iff both = v_3(y);
- the D3 formula against the exhaustive residue check.

D4 as stated: FALSE AS STATED. The instance is y = 18 at j = 1: 107 and 109 are twin, and both have depth 2, not 1. The
twin columns with v_3(y) > j are:
- j = 1: y = 18, 45;
- j = 2: y = 135, 270, 378, 432;
- j = 3: y = 1620, 3483;
- j = 4: y = 7047, 10692, 13608, 17010, 23328, 29403, 30618, 35478, 38637.

Counterpoint: the statement meant "depth j" as "divides a leg of level j", which also holds at deeper members (a member
of depth 2 divides legs of levels 0, 1 and 2). Adjudication: under that reading, the statement is D4' and it is PROVED.
With depth as defined (the largest level), D4 fails exactly at twin columns with v_3(y) > j; there the twin members
have depth v_3(y). The refutation refutes only the reading "depth = j".

### 2.3 Part 2: the rows of one base along the levels (session124c.py, session124c_out.txt; 52 rows printed in full)

Scan: all 5,761,453 primes 5 <= q < 10^8; the 1,920,277 with v_3(q^2 - 1) >= 2 were iterated under T mod q for n = 1, 2, 3
and k = 1..12. The factorizations of the slots are complete; no cap.

Rows / prime-slot rows per level:

| n | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 | k9 | k10 | k11 | k12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2/2 | 3/0 | 5/0 | 0/0 | 2/0 | 1/1 | 2/0 | 0/0 | 1/0 | 0/0 | 0/0 | 0/0 |
| 2 | 3/1 | 5/0 | 1/0 | 2/0 | 3/0 | 1/0 | 2/0 | 0/0 | 0/0 | 1/0 | 1/1 | 0/0 |
| 3 | 3/1 | 5/1 | 1/0 | 2/0 | 2/2 | 2/1 | 0/0 | 1/0 | 1/0 | 0/0 | 0/0 | 0/0 |
| expected per base | 3.74 | 3.07 | 2.58 | 2.18 | 1.86 | 1.57 | 1.33 | 1.11 | 0.91 | 0.73 | 0.57 | 0.41 |

Totals: 52 rows (band [37, 83]) and 10 prime-slot rows (band [5, 29]).

The prime-slot rows, with the regime column (slot below F_k^2):
- n = 1, k = 1: 199 / 197, aligned (both legs prime: T(6) = 198), regime.
- n = 1, k = 6: 21944359 / 21944357 (y = -3^6 * 5017), outside the regime (F_6^2 = 19,123,129).
- n = 2, k = 1: 19 / 17, regime.
- n = 2, k = 11: -37200869 / 37200871 (y = 3^11 * 35), regime.
- n = 3, k = 1: 109 / 107, regime.
- n = 3, k = 2: 2269 / 2267, regime.
- n = 3, k = 5: 1277209 / 1277207, regime.
- n = 3, k = 5: 61848361 / 61848359, outside the regime.
- n = 3, k = 6: 183709 / 183707, regime.
So `certRow n k` holds at (1, 1), (2, 1), (2, 11), (3, 1), (3, 2), (3, 5), (3, 6).

Structural checks, 0 exceptions each:
- 3^k | y;
- slot = 1 mod 2 * 3^(k+1);
- depth(slot) <= v_3(y);
- a prime slot has depth v_3(y) >= k;
- inside the regime, slot prime iff depth(slot) >= k.

Classes of the slots: 2 aligned, 3 shared, 47 private. As pre-registered, no class test was run: a sample of at most
five rows per level and base cannot show a distribution mod d.

### 2.4 The box in the regime, and how it stands to F1, F2, F3

`certFree n`: for every K there are a level k >= K, k >= 1, and a column y != 0 such that:
- both members are below F_k^2;
- 1 - 6y divides a level-k leg of n;
- 1 + 6y divides a level-k leg of some base n'.
No prime appears.

- It gives F2: `cert_level`, certFree n implies levelFree n. Through K83 it then gives F3 and unbounded twin bases
  with 3 | n'.
- `cert_iff`: certRow n k is exactly a prime-slot row of level k of n with both members below F_k^2. So certFree n is F2
  restricted to rows inside the square of the floor. The base n' of the second member is never a constraint: it
  exists whenever the member is prime (`deep_member`).
- Whether F2 gives it is OPEN in both directions (corrected in session 125). An F2 row can lie above F_k^2 (n = 1,
  k = 6: 21944359 > F_6^2), but that row shows only that it is not a regime row.
- Quantifier: for all K, there exist k >= K, y and n'. The base is fixed for the row and free for the slot.
- The base-free form (WRITTEN): "for every N a column |y| > N, a level k >= 1 and bases n, n' with both members
  dividing level-k legs below F_k^2". This is equivalent to "twin bases y with 3^k | y and 6|y| + 1 < F_k^2, k >= 1, are
  unbounded" (`twin_cert`, `regime_twin_iff`). It gives F3 (k >= 1 gives 3 | y). Whether F3 gives it is OPEN in both directions
  (corrected in session 125): F3 puts no bound on y against its 3-part, but no proof separates the two.

Prior art: the N -+ 1 primality certificates with a factored part F of N -+ 1 and F^2 > N (Pocklington 1914; Lehmer
1927; Brillhart, Lehmer and Selfridge 1975, the Lucas-sequence side for N + 1). Here F = 2 * 3^(k+1) is supplied by the
tower, and the leg divisibility supplies the element of order 3^(k+1).

## 3. The converging question

In the regime the twin statement of a column is a statement about two depths. Is there a relation of the construction
between depth(1 - 6y) and depth(1 + 6y) along y = 3^j w that is not a congruence on a base?

There is one relation: the common ceiling.
- Both members share the number 6y. 1 - 6y is 1 minus it and 1 + 6y is 1 plus it, so both are +-1 mod 2 * 3^(v_3(y)+1)
  and no further.
- Every divisor of a level-k leg is +-1 mod 3^(k+1) (`leg_class`). So depth(1 - 6y) <= v_3(y) and
  depth(1 + 6y) <= v_3(y) (`leg_column`, for every member, prime or not).
- A prime member reaches the ceiling (`gate_depth` with `deep_member`). In the regime, a member reaches level j iff it
  is prime (`regime_twin_iff`).
- Exact hypothesis: y != 0, 3^j | y, 6|y| + 1 < F_j^2. Then the column is twin iff both depths equal v_3(y)
  (MEASURED: 708 columns, 0 exceptions).
- The mirror y -> -y exchanges the two members, and so exchanges the two depths.

Beyond the ceiling and the mirror there is no relation between the two depths. A member falls below the ceiling exactly
when a shallow prime divides it (v_3(p^2 - 1) <= v_3(y)). The two members are coprime. A gear p strikes 1 - 6y at
6y = 1 mod p and 1 + 6y at 6y = -1 mod p, and these are disjoint classes of the shared number. The deficit of one member
does not constrain the deficit of the other.

The object that stops it: the teeth of the gears below F_j on the column coordinate w = y / 3^j.
- Every prime below F_j is shallow at level j (a deep prime is >= F_j).
- A composite member in the regime has its least prime factor below F_j.
- So in the regime the depth deficit of a member is a strike by a gear p < F_j.
- On w, gear p strikes at the tooth pair w = +-(6 * 3^j)^(-1) mod p. The pair is symmetric about the origin w = 0 (the
  mirror), and its phases are the inverses of one integer, 6 * 3^j.
- From scale j to j + 1 each tooth pair is multiplied by 3^(-1) mod p, and the window w < F_j^2 / (6 * 3^j), about
  6 * 3^j, grows by 3. The gear set grows by 3 as well.
- What remains for the box at a base n: levels k where a row q* of n lies below F_k^2 with its slot outside every tooth
  pair of the gears below F_k. Equivalently, certRow n k for unboundedly many k (instances measured at levels 1, 2, 5,
  6, 11).

Next test, on that object. For j = 1..6, write the covering of the window [1, W_j] of w (W_j the largest w with
6 * 3^j w + 1 < F_j^2) by the tooth pairs +-(6 * 3^j)^(-1) mod p of the gears p < F_j, as fields:
- one row per gear, columns w;
- the first gear to strike each column, and the offsets of the strikes from the origin w = 0;
- which open columns at scale j stay open at scale j + 1 under the multiplication of every tooth by 3^(-1);
- which joining gears (F_(j-1) <= p < F_j) close them.
Pre-register that the joining gears close a share near their two-classes-each count, and look for a joining gear
whose teeth are forced away from the images of the open columns.

## 4. Laws

- L85.1 (PROVED, `prime_floor`, `regime_prime`). A divisor of a level-k leg below F_k^2 is prime.
- L85.2 (PROVED, `twin_cert`). Two leg divisibilities below the squares of their floors certify a twin base.
- L85.3 (PROVED, `leg_class`, `leg_column`). The divisors of a level-k leg are +-1 mod 3^(k+1); a column member's depth is
  at most v_3(y).
- L85.4 (PROVED, `deep_row`, `deep_member`). A prime is a divisor of a leg at every level below v_3(p^2 - 1).
- L85.5 (PROVED, `regime_twin_iff`, `cert_level`, `cert_iff`). In the regime: twin iff both members divide legs of the
  level; the regime box gives F2 and is F2 on rows below F_k^2.
- L85.6 (WRITTEN; MEASURED on 1416 members, 0 exceptions). depth(m) = min over p | m of v_3(p^2 - 1) - 1.
- L85.7 (MEASURED, 708 columns, 0 exceptions). In the regime, twin iff both depths = v_3(y); non-twin pairs always have
  one entry below j.

## 5. Open items

- Closed here: D1, D2, D4' and the regime box (PROVED); D4 as stated (FALSE AS STATED, y = 18, j = 1).
- Measurement with no structural content: the row and prime-slot counts of part 2 (inside the bands).
- Genuinely open:
  - the composite case of D3 as a kernel statement (Hensel and CRT; WRITTEN);
  - certFree n for one base. Its stop object is the teeth of the gears below F_k on the column coordinate (section 3).

## 6. Files

- Kernel: C:/dev/primes/proofs/LineSK85Regime.lean, imports LineSK84Return. Command (PowerShell):
  `Set-Location C:\dev\primes\proofs; lake env lean --threads=1 -o .lake/build/lib/lean/LineSK85Regime.olean
  LineSK85Regime.lean`. The first run printed nothing, exit 0.
- session124_axioms.txt: 1071 lines through K85, 0 errors, no sorryAx. K85's 14 theorems: 13 on propext,
  Classical.choice and Quot.sound; `prime_five` on propext and Quot.sound.
- session124b.py, session124b_out.txt (part 3); session124c.py, session124c_out.txt (part 2).
