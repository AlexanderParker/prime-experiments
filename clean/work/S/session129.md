# Session 129, line S: one base, and what the Chinese remainder step gives toward it

Parent: session 128 (`session128.md`). The open item since session 126 is "windowFree gives certFree at some base". This
session works out what the Chinese remainder step gives toward it, and exactly where it stops.

Notation: N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
- A **twin column of scale j** is a column y with 3^j | y, y != 0, both members 1 -+ 6y prime and below F_j^2.
- A **regime row** of base n at scale j is `certRow n j` (K85): a twin column y of scale j whose member 1 - 6y divides
  a level-j leg of n. Taking y of either sign lets either member serve.

## 0. Record points from the check of session 128

- The peer rebuilt LineSK89Deep (exit 0, 303 lines, 20 theorems, 2 definitions) and the audit through K89
  (1130 lines, 0 errors). Every count was reproduced.
- **Bound convention.** Session 128 counts centers with M + 1 < F_j^4; the peer counts M < F_j^4. The two differ at one
  center, M = F_j^4 - 1:
  - scale 2: 6742 deep twins (1425 with a composite member) under M + 1 < F^4, against 6743 (1426) under M < F^4;
    7890479 is prime and 7890481 = 53^4;
  - scale 1: 709 open-not-deep centers under M + 1 < F^4, against 710 under M < F^4; 83519 = 47 * 1777 and
    83521 = 17^4.
- **Scope of "no map lowers the size".** Session 128's statement "no map in the construction lowers the size and keeps
  the depth" is a statement about five maps: negation, divisors and products, T, D_k, and moving X within its class
  mod M^2 - 1.
- **F1 and F2 are not run as posed.** By `aligned_iff`, the fibre of a window center is nonempty exactly when the
  column is twin, so a law of the fibre's structure is a law about columns already twin. F1 is decided by the order
  laws before any computation.
- Prior art: for moduli that are powers of a fixed prime, the least prime in a progression is known below the modulus
  to the power 2.1115 (Banks and Shparlinski 2019). The one-member window form asks for exponent 2.

## 1. Pre-registration

### 1.1 Theory

A row of base n at scale j through the member p is the condition p | T^j(6n) -+ 1. That depends only on n mod p
(`row_class`, K79). For distinct primes, the residue classes of a base can be chosen independently (`crt_free`, K80).
So every finite set of rows, at distinct members, is carried by one class of bases modulo the product of the members.

Two facts limit how often one base can use a member:
- A prime divides at most one leg of one base over all levels (`gear_one_leg`, K74). Once the orbit lands on -+1
  mod p it moves to -+2 and stays there (`return_no_row`, K84).
- So a column serves a base at most twice, once through each member.

The step from "every finite set of scales" to "unboundedly many" changes the modulus from a finite product to an
infinite one. The class of bases is then a point of the inverse limit of Z / (p_1 ... p_r), and that point need not be
an integer.

### 1.2 Statements, with what K50-K89 decide first

| id | statement | K50-K89 | prediction |
|---|---|---|---|
| H1 | a prime is a row of one base at one level at most; one twin column gives a base regime rows at no more than two scales | decided: `gear_one_leg` / `legs_disjoint` (K74) | PROVED (`row_once`, a wrapper stated for members) |
| H2 | for distinct twin columns y_i of scales j_i, one base n has certRow n j_i for every i | not as a statement; the pieces are `deep_member` (K85), `row_class` (K79), `crt_free` (K80) | PROVED for every finite list (`rows_crt`, `finite_rows`) |
| H3 | windowFree iff for every J and r some base has certRow at r distinct levels >= J; certFree n iff for every J and r, n itself has certRow at r distinct levels >= J | not decided | PROVED (`window_finite`, `cert_finite`); the gap between windowFree and "certFree at some base" is exactly the exchange of "for every r there is a base" for "there is a base for every r" |
| H4 | a regime row at scale j through member p means 6n is a root of T^j(X)^2 = 1 mod p | the row-residue law is `row_class` | PROVED (`row_square`). The construction leaves the residues free at every finite set of members (`finite_rows`). It ties residues at different members only through the integer itself. The maps `level_orbit`, `transfer_level` and `tower_return` act on one prime or one base orbit and do not tie two primes |

### 1.3 Computed check (Part 2), on record data, able to fail

The twin columns of W_1, W_2 and W_3 are the window deep twins of scales 1, 2 and 3. Each regime row is tested with
T^j(6n) mod p.

- **Q1.** The least base n >= 1 with regime rows at scales 1 and 2 is n = 3. Base 1 has a row at scale 1 (197, 199)
  but none at scale 2: its level-2 legs are 53 * 146449 and 7761799, and 53 is not a twin member. Base 2 is
  undecided by hand. Refutation: base 2 has a scale-2 row.
- **Q2.** The least base n >= 1 with regime rows at scales 1, 2 and 3 lies in [4, 30]. Base 3 has rows at 1, 2, 5, 6
  and not at 3 (session 124). Refutation: the least is outside [4, 30].
- **Q3.** The construction of H2 returns them. For each choice of one member per scale, it gives the least positive
  base in the CRT class; the least over all choices equals the least found by direct search, in Q1 and Q2.
  Refutation: a mismatch.

### 1.4 Scorecard

| id | prediction | result |
|---|---|---|
| H1 | PROVED | PROVED, `row_once` (from `legs_disjoint`) |
| H2 | PROVED | PROVED, `rows_crt`, `finite_rows` |
| H3 | PROVED, with cert_finite | PROVED, `window_finite`, `cert_finite` |
| H4 | PROVED (row_square); residues free at every finite set | PROVED, `row_square`; freedom at every finite set is `rows_crt` |
| Q1 | least base with rows at scales 1, 2 is 3 | held: n = 3 (109 at scale 1, 2269 at scale 2); base 2 has no scale-2 row |
| Q2 | least base with rows at scales 1, 2, 3 in [4, 30] | held: n = 26 (17, 109, 7127) |
| Q3 | the CRT construction returns the least bases | held: 20304 classes give 3; 30139776 classes give 26 |

## 2. Results

### 2.1 Kernel: LineSK90Base

The file imports LineSK89Deep. It has 175 lines, 1 definition (`twinCol`) and 10 theorems, and it built clean on the
first run. The audit through K90 has 1140 lines, 0 errors and 0 sorryAx. `row_square` and `cert_finite` use propext
and Quot.sound; the other 8 use the three standard axioms.

| statement | theorems |
|---|---|
| H1 | `row_once`: a number r with \|r\| > 1 dividing a level-j leg and a level-k leg of one base n forces j = k and the same sign |
| H2 | `rows_crt`: for a finite list of (scale, column) pairs with distinct columns, prime left members and 3^j \| y, one base carries every left member on its level-j leg. `finite_rows`: one base has certRow at every scale of a finite list of distinct twin columns |
| H3 | `window_col`, `col_big`, `window_list`, `cert_win`. `window_finite`: windowFree iff for every J and r some base has certRow at r distinct levels >= J. `cert_finite`: certFree n iff for every J and r the base n has certRow at r distinct levels >= J |
| H4 | `row_square`: for a prime p, a row of n at level j through p is p \| T^j(6n)^2 - 1 |

### 2.2 The decisions

- **H1. PROVED.**
  - A prime p divides at most one leg of a base over all levels. Once the orbit of 6n reaches -+1 mod p, it moves to
    -+2 mod p and stays there (K84 `return_no_row`).
  - So one twin column gives a base regime rows at no more than two scales, once through each member.
  - Both members can serve one base at one level. That is the aligned case (`aligned_iff`), seen at base 1 (197, 199,
    scale 1), base 19 (107, 109, scale 1), bases 34, 55, 59 (107, 109, scale 2) and base 44 (9719, 9721, scale 3).
- **H2. PROVED** for every finite list of distinct twin columns, with no condition on the scales beyond distinct
  columns.
- **H3. PROVED.**
  - windowFree is "for every J and r there is a base with r rows at levels >= J".
  - certFree n is "for every J and r, the base n has r rows at levels >= J".
  - "certFree at some base" is "there is a base such that for every J and r, ...".
  - So the gap is exactly the order of the quantifiers. Every finite stage is decided by the Chinese remainder step.
- **H4. PROVED (`row_square`).** With `row_class`, a row through p depends only on n mod p.
  - The row residues of n mod p form a set R_j(p) of exactly 2 * 3^j classes: 3^j for each leg. Measured: every
    member of W_1..W_4 has 6, 18, 54 and 162 row residues.
  - What one integer must satisfy: at unboundedly many levels j, its residue mod some twin member p of scale j lies in
    R_j(p). Equivalently, the leg pair T^j(6n) -+ 1 has a prime factor in [F_j, F_j^2) whose column is twin. The lower
    end F_j is forced by depth.
  - The construction leaves the residues free at every finite set of members (`rows_crt`).
  - It ties residues at different members only through the integer itself.
  - The maps named in the brief act on one prime, or move one base along its own orbit:
    - `row_class`: one prime, residue to row;
    - `crt_free`, `edge_of_residue`: free joining at distinct primes;
    - `level_orbit`: shifts levels along the orbit of one base;
    - `transfer_level`: moves a row between the levels of one Lucas point;
    - `tower_return`: the period of one prime.
    None of them ties the residue at one twin member to the residue at another.

### 2.3 Part 2: bases with rows at several scales (session129b.py, session129b_out.txt)

The twin columns on record:

| scale | F_j^2 | twin columns |
|---|---|---|
| 1 | 289 | 6: 18, 72, 108, 180, 198, 270 |
| 2 | 2809 | 8: 108, 270, 432, 810, 1620, 1998, 2268, 2592 |
| 3 | 25921 | 14: 810, 1620, 2268, 2592, 4050, 5022, 7128, 9720, 10530, 13932, 16362, 17658, 20898, 21060 |
| 4 | 235225 | 26, listed in the output |

The row profile of bases 1..60 at scales 1..4 is printed in full in the output. Least bases:

| scales | least base (direct search) | members | CRT construction over every member choice |
|---|---|---|---|
| 1, 2 | 3 | 109, 2269 | 20304 classes, least positive base 3 |
| 1, 2, 3 | 26 | 17, 109, 7127 | 30139776 classes, least positive base 26 |
| 1, 2, 3, 4 | 27 | 19, 269, 809, 54919 | not run |

- Base 3's rows at scales 1 and 2 agree with the session-124 record (levels 1, 2, 5, 6).
- Base 2 has a row at scale 1 (19) but none at scale 2.
- Base 1 has a row at scale 1 only, through both members, aligned.

## 3. Mechanism (Part 3)

**The step that supplies the base in H2** is the Chinese remainder step (existence step E4) at distinct primes.
- Each member is a prime, and distinct columns give non-associate primes: 1 - 6y = +-(1 - 6y') forces y = y', or
  2 = 6(y + y').
- The step consumes three things:
  - for each member, one residue class of bases that holds it on a leg, supplied by `deep_member`, that is by the
    roots-of-unity step E3;
  - the coprimality of the members;
  - the product of the members as the new modulus.
- It returns one class of bases modulo that product.

**What changes when the set of scales is unbounded.**
- The modulus becomes an infinite product, and the Chinese remainder step only produces classes modulo finite products.
- A choice of rows at every scale defines a nested sequence of classes C_1 ⊃ C_2 ⊃ ... (C_r modulo p_1 ... p_r). An
  integer lies in all of them exactly when the least positive representatives of the C_r are eventually constant.
- The step guarantees each C_r is nonempty; it says nothing about the representatives staying bounded.
- In the record data the least bases grow as the scales are added: 3, then 26, then 27.
- Prior art: CRT gives every finite pattern; the inverse limit of Z / (p_1 ... p_r) contains non-integer points (the
  profinite completion). The step that would choose an integer point is not in the construction.

## 4. The converging question (Part 4)

Is there a law tying one base to twin columns at unboundedly many scales? In K50-K90 there is not, through any of the
three named routes:
- **The level orbit.** `level_orbit` turns rows of n at levels >= j into rows of the orbit point
  m_j = T^j(6n) / 6 at levels >= 1. The members keep their depth j + k, so they lie in [F_(j+k), F_(j+k)^2). A row of
  n at level j + k is a row of m_j at level k without the window bound of level k. The orbit moves a base's levels; it
  creates no row.
- **The transfer of rows between levels.** `transfer_level` keeps one Lucas point and one prime.
- **The mirror of the two legs.** The two members of one column can sit on the two legs of one base at one level (the
  aligned bases above). By H1 that gives at most one scale per column.
- **The legs of one base at different levels have no common prime factor** (`legs_disjoint`), and
  T(x) -+ 1 = x^3 - 3x -+ 1 has no factor shared with x -+ 1.

**The exact object that stops it: the window part of the legs of one base.**
- Define W_j(n) as the set of prime factors of T^j(6n)^2 - 1 that lie in [F_j, F_j^2).
- Every prime factor of the leg pair is at least F_j (`prime_floor`), so W_j(n) is exactly the part of the leg pair
  that can carry a regime row.
- certFree n holds iff, at unboundedly many levels, W_j(n) contains a member of a twin column (`cert_finite`).
- The object splits into two parts:
  - a located part: W_j(n) is nonempty, a statement about the size of the least prime factor of the cyclotomic pair
    Phi_(2*3^(j+1))(v) * Phi_(3^(j+1))(v) at the point of base n;
  - a coupling part: some element of W_j(n) has its column partner prime.
- Prior art: primitive prime divisors of Lucas sequences (Zsigmondy; Stewart). A primitive divisor below the index
  squared is the open form here.

**Next test: the small deep factor.**
- Statement D1: for every base n >= 1 and every level j >= 1, the leg pair T^j(6n) -+ 1 has a prime factor below
  F_j^2.
- Refutation: a base and level whose leg pair has every prime factor >= F_j^2.
- Records already in hand: base 1, level 2 has 53 < 2809; base 7 has rows only at scale 4 in the profile, but D1 asks
  for any small factor, twin or not.
- If D1 holds, the box at one base reduces to the coupling part at the small factors. If D1 fails, the failing
  (n, j) is the object: a leg pair whose every factor lies above the window.
- Before computing, the K50-K90 status of D1 is to be written first: `prime_floor` gives the lower end, and no law
  gives an upper end.

## 5. Counterpoints and adjudications

1. **H3 and the quantifier gap.**
   - Counterpoint: H3 only restates the definitions; the exchange of quantifiers is the whole problem.
   - Adjudication: H3 is a theorem with content. The forward direction needs H2, the Chinese remainder joining, and the
     distinctness of columns at growing scales (`col_big`: |y| > j). It places the whole gap at one quantifier
     exchange, with every finite stage decided. That is the exact location the brief asked for.
2. **H1 and alignment.**
   - Counterpoint: a column used through both members at the same level looks like two rows.
   - Adjudication: it is one level with two members, the aligned case. H1 bounds the number of scales, at most two,
     not the number of members.
3. **Q2.**
   - Counterpoint: the least bases 3, 26, 27 are a table of growing sizes.
   - Adjudication: they are a check of H2 on record data, pre-registered and able to fail (Q1 could have failed at base
     2). No step of the argument rests on them.
4. **Part 4.**
   - Counterpoint: "no law in K50-K90" is a statement about the kernel, not about the construction.
   - Adjudication: it is stated as such: about the maps of K50-K90 named in the brief (`level_orbit`, `transfer_level`,
     the mirror, `tower_return`, `row_class`, `crt_free`, `edge_of_residue`). The stop object W_j(n) is defined from
     the construction, and the next test is posed on it.

## 6. Laws (session 129)

- L90.1 (H1): one prime divides at most one leg of one base over all levels; a twin column serves a base at most at
  two scales. PROVED, `row_once`.
- L90.2 (H2): every finite set of distinct twin columns is carried by one base. PROVED, `rows_crt`, `finite_rows`.
- L90.3 (H3): windowFree iff for all J and r some base has r rows at levels >= J; certFree n iff for all J and r, n has
  r rows at levels >= J. PROVED, `window_finite`, `cert_finite`.
- L90.4 (H4): a row through p is p | T^j(6n)^2 - 1, a condition on n mod p with 2 * 3^j solutions. PROVED,
  `row_square` with `row_class`. The count 2 * 3^j is MEASURED on W_1..W_4, with 0 exceptions.
- L90.5: certFree n iff W_j(n) holds a twin member at unboundedly many levels; W_j(n) lies in [F_j, F_j^2) by
  `prime_floor`. Written from `cert_finite`.

## 7. Open items

- OPEN: windowFree; levelFree n; certFree at some base.
- OPEN: D1, the small deep factor (next test).
- OPEN, for the kernel: the lifting step (G3a); "deep twin gives N_j | M".

## 8. Files

- `C:/dev/primes/proofs/LineSK90Base.lean`.
- `session129_axioms.txt` (1140 lines, 0 errors).
- `session129b.py` and `session129b_out.txt`: the twin columns of W_1..W_4, the row residue counts, the row profile of
  bases 1..60, the least bases, and the CRT construction.
