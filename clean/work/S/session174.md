# Session 174, line S: the goal tests of the carry's ideas, and the cap law CAP in the kernel

Child of S173 (`session173.md`: the origin object; no statement on it passed; the shadow is the carry, the gears
between a construction's controlled set and the square root of the member). Brief of 2026-12-30:
- run the goal tests of ideas 48-i and 48-ii (`unstick_S.md` section 48) first;
- then prove in the kernel the cap law CAP, as `proofs/LineSK114Cap.lean`.

One session, one target. Computation, `session174a.py` with `session174a_out.txt`, covers levels 1 to 6 and gears up
to 97 only. It is bounded and runs no full-period scan and no search. Every member is factored completely, and no
factorization is capped. Labels: PROVED (kernel or written proof), WRITTEN, COMPUTED, MEASURED, HEURISTIC.

## 0. Findings first

- **CAP is PROVED in the kernel (K114, `LineSK114Cap.lean`, 7 theorems, 0 sorryAx).**
  - Statement: for M >= 361, K > 0 and K < M^2, there is a prime p with 5 <= p, p * p <= M and p not dividing K
    [KERNEL `cap`].
  - Divisibility form: if every such gear divides K > 0, then K >= M^2 [KERNEL `cap_dvd`].
  - What the proof actually gives is stronger: if every prime 5 <= p <= n divides K > 0 and n >= 19, then
    K >= (n + 1)^4 [KERNEL `cap_four`]. With n = floor(sqrt M), (n + 1)^4 > M^2.
  - Instances [KERNEL]:
    - `cap_le`: any controlled integer K <= M. This covers HOME, with K = M_z against the member 18 M_z + 1.
    - `cap_lift`: K = 9^k - 1 against any member M >= 3^k. This covers LIFT.
    - `cap_union`: K = A (9^k - 1) against any member M >= A 3^k. This covers the lift composed with a home image.
  - The threshold 361 = 19^2 is exact. The bound fails for 333 values of M in 25..360 and holds at M = 289, 290 and
    291. It holds at the largest M for every floor(sqrt M) from 19 to 1000 (COMPUTED, 0 exceptions).
- **The four goal tests: all four fail. Two are decided by CAP, and one by K95 as well.**

  | idea | what the goal test decides | verdict | decided by |
  |---|---|---|---|
  | 48-i(i) | whether the closing gears of the carry occupy a set of classes mod N_j fixed by the offsets | fails: on a run from the origin the class of the closing gear is the gear itself, so a class law is the Bezout form | the class law (S173) and K112 `gear_strike` |
  | 48-i(ii) | whether the tooth side's mass converges at a free range | fails: at a fixed q it grows like 2 ln(ln sqrt M / ln q); it stays bounded only when M stays below a fixed power of q, the band's fixed range (C41) | Mertens (a check); no kernel law |
  | 48-ii(i) | whether a gear above the lift's controlled set must strike the lift orbit | decided yes by its order: it blocks and does not open. The orbit's twin count converges (COL) | K95 `meets_pm`; CAP `cap_lift` |
  | 48-ii(ii) | whether the gears of M and of 9^k - 1 together reach sqrt(member) | fails at every member >= 361 | CAP `cap_union` |

- **CAP read back (item 3).**
  - Hypothesis used: only that every prime 5 <= p <= floor(sqrt M) divides one positive K. Primality is used only to
    make the primes coprime. The proof uses Bertrand's postulate (Mathlib), applied by halving.
  - C46 (new, PROVED): a statement through the origin whose controlled set is the prime divisors of one positive
    integer K certifies no column with a member M >= 361 unless K >= (floor(sqrt M) + 1)^4.
  - What CAP leaves: controlled sets not given by the divisors of one integer below M^2. These are:
    - the residue-avoiding run, with integer P_q, which is far above M^2; the window certificate is this case;
    - the class-controlled members (the order law: every prime divisor of the member forced into a class);
    - the primality of both members (deepLine restated).
- **Rung.** CAP proves no rung of the chain. It is a cap on the constructions through the origin.
- **Kernel.** K114 is the first kernel move since session 171. Before this one, two sessions had passed without a
  move (172 and 173).

## 1. Record points (the manager's check of S173, applied)

Written into `session173.md` (2.2, the findings, and section 9), C45 in `line_S_construction.md`, `unstick_S.md`
section 48, `STATE.md` and `TREE.md`.

1. **The manager's independent check of session 173.** Checked:
   - session 173 committed and pushed (f9ef007), with no kernel file, proofs/ unchanged and LineSAxioms.lean
     unchanged;
   - w_1 .. w_11 = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105, 35, and the level step: t_(j+1) = t_j exactly when 3 | w_j
     (j = 1..10);
   - the run from the origin at j = 1..6: 89 columns, 83 struck, 33 with exactly one real striker, largest member
     139969;
   - the 8 single-striker columns open to every gear <= 29, each factored: 1457 = 31 * 47 (j = 4, w = 3, and j = 5,
     w = 1), 4859 = 43 * 113, 6319 = 71 * 89, 20413 = 137 * 149, 23329 = 41 * 569, 37909 = 167 * 227,
     52487 = 73 * 719;
   - R_j(q): first certified at q = 5, 11 and 29 for j = 1, 2, 3, and at no q <= 97 for j = 4..6. All 60 certified
     entries are twin columns;
   - the Bezout form: 0 exceptions in 220 (j = 0..4, p < 200);
   - L_q = 2, 6, 30, 30, 120, 360, 3960, 27720, 27720 at q = 5..31, with every gear 5..q dividing 9^(L_q) - 1, and
     3^(L_q) > q^2 from q = 7;
   - ORL: w_j <= j^3 at j = 1..11;
   - the leg-prime law, strictly: over 206 leg primes (j = 1..3, p < 3000) a level-j leg prime strikes no column w
     with 0 < w < p - (p +- 1)/N_j other than its own, with 0 exceptions. At w = p - (p +- 1)/N_j exactly it strikes
     the other member, once per prime.

   Not checked:
   - the COL sums (2.9964 and the tail);
   - the ORL sum 0.5015;
   - the ORB values ln(L_q)/delta_q;
   - HOME beyond z = 5;
   - the division-map count (78) and the mirror count (4207);
   - the text of section 13 of `line_S_construction.md` and the STATE.md edits.
2. **The leg-prime law, written with the strict distance** (`session173.md` 2.2 and its findings line; C45).
   - A level-j leg prime p = +-1 mod N_j divides no member at a column w with 0 < w < p - (p +- 1)/N_j, other than at
     its own column (p +- 1)/N_j, where it is the member.
   - At w = p - (p +- 1)/N_j exactly it divides the other member, (N_j - 1) p.
   - Proof (WRITTEN): for p = -1 mod N_j the left walk is (p + 1)/N_j + pZ and the right walk is
     -(p + 1)/N_j + pZ. The first positive right column is p - (p + 1)/N_j, where the right member is
     N_j p - p = (N_j - 1) p. The case p = +1 mod N_j is the mirror image.
3. **Sessions since the kernel last moved:** two (sessions 172 and 173) before this one. This is session 174. It
   moves the kernel (K114).

Memory: every computation here is bounded, chunked by level, and runs in seconds. Nothing was left out for memory.
One part is restricted by the level rule and stated: 48-ii(i)'s lift orbits are read as residues mod p, over one
period per gear (gears 5..97); the lifted members are formed as integers only at levels <= 6.

## 2. The goal tests of 48-i and 48-ii (item 1)

Notation: N_j = 6 * 3^j; q = 29 is the controlled range of the runs; a tooth is a member p r with p the only real
striker of its column (p^2 <= member) and p > q, so p is a gear of the carry.

### 2.1 48-i(i): the classes of the carry's closing gears

- What the goal test decides: whether the gears that close the run from the origin occupy a set of classes mod N_j
  that the gears' offsets fix, independently of size.
- The test (WRITTEN, with an instance):
  - At a column w < N_j a real striker p has p^2 <= N_j w + 1 < N_j^2, so p < N_j, and the class of p mod N_j is p
    itself; the same holds for r when r < N_j. Every run from the origin on record has w < N_j: w_j <= 105 at
    j <= 11 (35 at j = 11), against N_j = 18, 54, ....
  - So the "class" of a closing gear is the gear, and the class law p r = -+1 mod N_j is the integer equation
    p r = N_j w -+ 1 of the tooth. The offset of p is fixed by its class through the Bezout form (S173 2.2, K112
    `gear_strike`). Which gears close a run is decided by which p lie in (q, sqrt(member)], a size fact.
  - COMPUTED, the run's 8 teeth: the (p, r) classes are (31, 47), (43, 113), (71, 89), (31, 47), (137, 149),
    (41, 569), (167, 227), (73, 719). They equal the primes, and p r = N_j w -+ 1 holds with 0 exceptions.
  - MEASURED, a wider bounded window w <= 1000 per level, against a uniform spread over the phi(N_j) = 2 * 3^j unit
    classes:

    | j | N_j | phi(N_j) | teeth | distinct classes of p | uniform expectation |
    |---|---|---|---|---|---|
    | 1 | 18 | 6 | 79 | 6 | 6.0 |
    | 2 | 54 | 18 | 103 | 16 | 18.0 |
    | 3 | 162 | 54 | 95 | 33 | 44.9 |
    | 4 | 486 | 162 | 90 | 49 | 69.2 |
    | 5 | 1458 | 486 | 85 | 54 | 78.1 |
    | 6 | 4374 | 1458 | 84 | 58 | 81.7 |

    The classes fall below the uniform count because the small carry gears recur, gear p closing about 2W/p columns.
    That is size again. Measurement, no structural content.
- Verdict: **fails.** The class reading is the Bezout form and the tooth equation restated. The occupied classes are
  fixed by size, not by the offsets.
- Decided by: the class law (S173, WRITTEN) and K112 `gear_strike` (a gear a N + e strikes at the mirror offsets +-a
  of its own column). CAP does not apply: the run's controlled set is all gears <= q.

### 2.2 48-i(ii): the tooth side's mass at a free range

- What the goal test decides: whether the strike mass of the carry's gears on a q-open column stays convergent, as
  the band's tooth mass does (TSC, C41), when q is free and the members lie above q^2.
- The test:
  - WRITTEN (Mertens): the mass is the sum of 2/p over q < p <= sqrt(M), which is 2 ln(ln sqrt M / ln q) + O(1/ln q).
    At a fixed q it grows without bound as M grows. It stays bounded only when M <= q^C for a fixed C. That is the
    band's fixed range: at M <= q^3 the mass tends to 2 ln 1.5 = 0.811 and is not summable over levels. It tends to
    0 only when M = q^(2 + o(1)), at the window.
  - COMPUTED, on levels 1..6 at q = 29, w <= 1000:

    | j | members up to | sqrt | carry mass | 29-open columns | twin | not twin | share not twin | 1 - prod(1 - 2/p) |
    |---|---|---|---|---|---|---|---|---|
    | 1 | 18001 | 134 | 0.664 | 193 | 100 | 93 | 0.482 | 0.491 |
    | 2 | 54001 | 232 | 0.867 | 198 | 74 | 124 | 0.626 | 0.585 |
    | 3 | 162001 | 402 | 1.056 | 196 | 65 | 131 | 0.668 | 0.657 |
    | 4 | 486001 | 697 | 1.227 | 192 | 47 | 145 | 0.755 | 0.711 |
    | 5 | 1458001 | 1207 | 1.382 | 199 | 46 | 153 | 0.769 | 0.753 |
    | 6 | 4374001 | 2091 | 1.531 | 194 | 32 | 162 | 0.835 | 0.787 |

  - COMPUTED, the mass at q = 29 as the member grows: 0.539, 1.329, 1.899, 2.344 and 2.708 at M = 10^4, 10^6, 10^8,
    10^10 and 10^12. Against 2 ln(ln sqrt M / ln 29) = 0.626, 1.437, 2.012, 2.459, 2.823.
  - COMPUTED, the band's fixed range (q < p <= q^1.5): 0.719, 0.778, 0.803, 0.808 at q = 29, 97, 997, 9973, against
    0.811.
- Verdict: **fails.** At a free range the tooth side's mass diverges. Convergence returns only with the band's fixed
  range (C41), or with the window when M = q^(2 + o(1)).
- Decided by: no kernel law; Mertens' estimate is a check on the construction. CAP does not apply.

### 2.3 48-ii(i): the carry above a lift

- What the goal test decides: whether a gear p above the lift's controlled set (the gears of 9^k - 1) must strike the
  lift orbit 3^k y of a twin column y at some k, by its order.
- The test:
  - WRITTEN from K95 (`meets_pm`, `strike_class`): p strikes 3^k y for some k exactly when +-(6y)^-1 mod p lies in
    the subgroup generated by 3 mod p. When <3> together with -<3> is all of (Z/p)*, p strikes every lift orbit, once
    in each period ord_p(3). So the answer is yes, by the order, for those gears. But that law blocks the orbit and
    does not open it.
  - COMPUTED (residues mod p, gears 5..97, one period each): the law and the direct residue check agree, with 0
    exceptions, at y = 3, 18, 135 (17, 19 and 17 gears strike). The forced gears are 5, 7, 11, 17, 19, 23, 29, 31,
    43, 47, 53, 59, 71, 79, 83 and 89, 16 of 23.
  - COMPUTED at levels 1..6: y = t_1 = 3, lifted to 3^k * 3 at k = 0..5, is twin only at k = 0. At k = 4 (level 5)
    the column is 1457 = 31 * 47, the carry tooth of the run from the origin. Gear 31 is outside the lift's set:
    9^4 - 1 = 6560 = 2^5 * 5 * 41.
  - The lift's own controlled set is capped [KERNEL `cap_lift`]: for k >= 1 and any member M >= 361 with M >= 3^k,
    some gear p <= sqrt M does not divide 9^k - 1.
  - As a route to deepLine, the lift orbit of one column is COL: the expected twin count converges (S173 3.5, C26).
- Verdict: **fails.** The structural answer (a forced gear strikes, by its order) is a blocking law already in K95.
  The opening side converges.
- Decided by: K95 `meets_pm`, together with CAP (`cap_lift`).

### 2.4 48-ii(ii): the lift composed with a home image

- What the goal test decides: whether the gears of M and the gears of 9^k - 1 can together reach the square root of
  the member at w in M Z, level j + k.
- The test:
  - PROVED [KERNEL `cap_union`]: the union is the set of prime divisors of K = M (9^k - 1). The member is at least
    6 * 3^(j+k) M - 1 >= M 3^k, so K < member^2, and for every member >= 361 some gear <= sqrt(member) is outside
    the union.
  - COMPUTED instances, levels j + k <= 6 with z = 5, 7 (30 instances): K < member^2 at all 30. The least
    uncontrolled gear is 7, 11 or 13 (the full table is in `session174a_out.txt`, Part B4).
- Verdict: **fails at every member >= 361**, by a kernel law.
- Decided by: CAP (`cap_union`).

## 3. CAP (item 2)

### 3.1 The statement, and whether K50-K113 decide it

- CAP (natural numbers): for M >= 361, K > 0 and K < M^2, there is a prime p with 5 <= p, p * p <= M and p not
  dividing K. Equivalently: if every prime p with 5 <= p and p * p <= M divides K > 0, then K >= M^2.
- K50-K113 do not decide it. The nearest laws:
  - K86 `gear_free_prime` is the certificate direction: all prime factors >= F and size < F^2 give a prime;
  - K46 `pow_le_prod` bounds a product of factors above c from below by a power of c. It gives no product over every
    gear of a range.
  - Bertrand's postulate is not in the K chain. MirrorLegs imports it, but MirrorLegs is outside the chain.
- Pre-registered test, one that can fail: the axiom audit of the new theorems shows no sorryAx. Breaking instance:
  any M >= 361 and K < M^2 divisible by every gear up to sqrt M.
- Rung: none. CAP is a cap on the constructions through the origin.

### 3.2 The proof (WRITTEN, then the kernel)

Let n = floor(sqrt M), so n >= 19 and M < (n + 1)^2. Suppose every prime 5 <= p <= n divides K > 0.

- Claim `cap_four`: (n + 1)^4 <= K for every n >= 19. Proof by strong induction on n.
  - Base, 19 <= n <= 37. 5, 7, 11, 13, 17 and 19 divide K and are pairwise coprime, so 1616615 | K. For n <= 22,
    (n + 1)^4 <= 23^4 = 279841 <= 1616615. For 23 <= n <= 37, 23 also divides K, so 37182145 | K and
    (n + 1)^4 <= 38^4 = 2085136 <= 37182145.
  - Step, n >= 38. Put m = floor(n/2) >= 19. Bertrand gives a prime p with m < p <= 2m <= n, so p | K. Write
    K = p K'. Every prime 5 <= r <= m is coprime to p (r < p) and divides p K', so it divides K'. By induction
    (m + 1)^4 <= K'. Since n + 1 <= 2(m + 1) and m + 1 >= 16:
    (n + 1)^4 <= 16 (m + 1)^4 <= (m + 1)^5 <= p K' = K.
- Then K >= (n + 1)^4 > M^2, against K < M^2.

The brief's route went through consecutive primes p < p'. Halving with Bertrand is the same argument with one
induction and no "next prime" object, so the kernel takes that form. The checks of the brief's route are reproduced
anyway: P(17) = 85085, 17^4 = 83521, 18^4 = 104976, 19^4 = 130321, P(19) = 1616615 >= 23^4 = 279841.

### 3.3 The kernel file and the audit

`proofs/LineSK114Cap.lean`, which imports LineSK113DeepLine and Mathlib.NumberTheory.Bertrand, inside namespace LineS.
Seven theorems:

| name | statement |
|---|---|
| `cap_four` | n >= 19, K > 0, every prime 5 <= p <= n divides K => (n + 1)^4 <= K |
| `cap` | M >= 361, 0 < K < M^2 => some prime p, 5 <= p, p * p <= M, p not dividing K |
| `cap_dvd` | M >= 361, K > 0, every such gear divides K => M^2 <= K |
| `cap_le` | M >= 361, 0 < K <= M => some such gear does not divide K |
| `nine_split` | 9^k = 3^k * 3^k |
| `cap_lift` | k >= 1, M >= 361, 3^k <= M => some such gear does not divide 9^k - 1 |
| `cap_union` | A > 0, k >= 1, M >= 361, A 3^k <= M => some such gear does not divide A (9^k - 1) |

Mathlib names used, found by search in `Mathlib/NumberTheory/Bertrand.lean` and core:
- `Nat.exists_prime_lt_and_le_two_mul (n) (hn0 : n ≠ 0) : ∃ p, p.Prime ∧ n < p ∧ p ≤ 2 * n`;
- `Nat.Coprime.mul_dvd_of_dvd_of_dvd` (arguments m, n);
- `Nat.coprime_primes`, `Nat.Coprime.dvd_of_dvd_mul_left`;
- `Nat.le_sqrt`, `Nat.sqrt_le`, `Nat.lt_succ_sqrt`, `Nat.mul_self_lt_mul_self`, `Nat.pow_le_pow_left`.

Build: `cmd /c "cd /d C:\dev\primes\proofs && lake env lean --threads=1 LineSK114Cap.lean > log 2>&1"`, exit 0 with no
warnings, at the third build. The first build timed out in an omega call with large literal divisibilities in
context; the second rejected an argument name. The olean was written with the explicit-LEAN_PATH form. The 7
theorems were added to `proofs/LineSAxioms.lean`.

Audit (`session174_axioms.txt`, 1471 lines; it was 1464): 0 lines with sorryAx. Every K114 theorem depends only on
propext, Classical.choice and Quot.sound (`nine_split` only on propext). The pre-registered test passes.

### 3.4 Checks (COMPUTED, `session174a.py` Part A)

- The base of the kernel route: (n + 1)^4 is within the bound used for every n = 19..37 (0 exceptions). The step
  inequality 16 (m + 1)^4 <= (m + 1)^5 holds at m = 19..1999 (0 exceptions).
- The threshold:
  - The bound fails (P(floor sqrt M) < M^2) at 333 values of M in 25..360, and holds at M = 289, 290, 291.
  - At M = 300, K = 85085 = 5 * 7 * 11 * 13 * 17 < 90000 is divisible by every gear up to 17.
  - At the largest M for each floor(sqrt M) = 19..1000 (M up to 1002000), 0 exceptions.
- LIFT, with K = 9^L - 1 against the member 6 * 3^L - 1:

  | L | K < M^2 | least gear p with p^2 <= M, not dividing K |
  |---|---|---|
  | 2 | yes | 7 (M = 53 is below 361; the instance holds anyway) |
  | 6 | yes | 11 |
  | 30 | yes | 17 |

- HOME, with K = M_z against the member 18 M_z + 1:

  | z | M | K < M^2 | least gear p with p^2 <= M, not dividing K |
  |---|---|---|---|
  | 5 | 91 | yes | 7 (M below 361) |
  | 7 | 631 | yes | 11 |
  | 11 | 6931 | yes | 13 |
  | 29 | 19409079691 | yes | 31 |

### 3.5 What CAP decides on the record

- The goal tests of LIFT and HOME (S173 3.3, 3.4) become kernel instances, `cap_lift` and `cap_le`, at every member
  >= 361. S173 wrote them from 9^(L_q) > M_q > q^4 and M_z > z^4.
- 48-ii(i)'s controlled set (`cap_lift`) and 48-ii(ii) (`cap_union`).
- The image half of the reach theorem a137: a column certified only through the gears of a mirror walk's modulus G
  (w in G Z) has its member above G, so CAP applies whenever G <= member. A137's window form is unchanged.
- Any construction that certifies a column through "w in K Z" or "K | 9^k - 1" with K below the square of the member.
- It decides nothing on the chain: no rung, and not deepLine, RFW, ORB or ORL.

Prior art, one line: CAP is the elementary bound that the product of the primes 5..x exceeds (x + 1)^4 from x = 19.
It is a weak form of Chebyshev's theta(x) >> x, proved by Bertrand halving as in Erdős's proof of the postulate.

## 4. CAP read back into the tree (item 3)

- **The hypothesis the kernel proof needed.**
  - Only this: every prime 5 <= p <= floor(sqrt M) divides one positive K. Nothing about how K was built, nothing
    about the column, and no window enter. Primality of the gears enters only through coprimality: distinct primes
    multiply into K.
  - The conclusion is K >= (floor(sqrt M) + 1)^4, more than M^2. The halving argument is not tied to the exponent 4.
    For any fixed c, the same step works with m + 1 >= 2^c (written; the base must be checked per c). So a
    controlled integer of any fixed polynomial size in M certifies nothing from some M_c on.
  - The cap is a size fact about one integer. A construction whose control of the gears is "p divides K" pays for
    every gear with a factor p of K. So covering the gears up to sqrt M costs a product of order e^(sqrt M).
- **C46 (new, PROVED, K114).** A statement through the origin whose controlled set is the prime divisors of one
  positive integer K, with a member M >= 361, certifies the column only if K >= (floor(sqrt M) + 1)^4 > M^2. In
  particular a lift (K = 9^k - 1), a home image (K = M_z) and their composition (K = M_z (9^k - 1)) certify no column
  with a member >= 361. A statement through the origin must therefore control the carry by a set that is not the
  divisors of one integer below M^2, and say which.
- **What CAP does not cover.** The controlled sets that are not the divisors of one integer below M^2:
  - the residue-avoiding run: gears <= q control a column by avoiding its two residues, not by dividing anything. The
    integer of the set is P_q, of size e^q, which is above M^2 for every M up to about e^(q/2). The window
    certificate (M <= q^2) is this case. Its open part is the run bound, the route of the S173 record, and it is
    not aimed at;
  - the class-controlled members: a member every prime divisor of which is forced into a class (the order law, K58
    `order_law_N`; the leg classes, K85 `leg_class`). The controlled set is then every gear outside the class, and
    the size of the members is the constraint (K111: the towers leave the band from level 3);
  - the primality of both members: deepLine restated.

## 5. Counterpoint and adjudication

- **48-i(i), fails.**
  - Counterpoint: the classes mod N_j could still carry a law at levels where the run is long (w >= N_j), and there
    p mod N_j is not p.
  - Adjudication: at w >= N_j the column is far beyond the run from the origin (w_j <= 105 at j <= 11 on the record),
    and the class of p is still fixed by p, by the Bezout form. A class law there is a statement about which primes
    lie in (q, sqrt M], a size question. The verdict stands.
- **48-i(ii), fails.**
  - Counterpoint: the measured share of 29-open columns that are not twin (0.835 at j = 6) is below 1, so the carry
    does not close everything, and the twin share stays positive at every level measured.
  - Adjudication: the twin share among q-open columns tends to 0 like (ln q / ln sqrt M)^2 (HEURISTIC). It stays positive at
    every finite level, and that is the count deepLine needs, not a convergence of the tooth side. A positive share at
    each level is the counting expectation of deepLine, the open statement restated. The verdict stands.
- **48-ii(i), fails.**
  - Counterpoint: the forced gears are a structural law of the kind the owner asks for: a mirror walk (the orbit
    under the dilation) that a gear must meet by its order. That is an alignment that cannot be blocked.
  - Adjudication: the law stands and is in the kernel (K95 `meets_pm`). It is an alignment of a striking gear with
    the orbit, which is the blocking direction. The owner's point asks for alignments of two open legs that cannot be
    blocked. Here the forced gears are the blockers, and the open side of the orbit converges (COL). The law is kept,
    and the verdict as a route stands.
- **48-ii(ii), fails.**
  - Counterpoint: the union could reach the square root at small members.
  - Adjudication: below 361 it can (the 333 failing M of 25..360). Those are finitely many members, and none has
    level growing with j. The verdict is for every member >= 361, by `cap_union`.
- **CAP as the target.**
  - Counterpoint: CAP is elementary (Chebyshev, Bertrand), so it adds nothing.
  - Adjudication: as mathematics it is a known size fact (prior-art line). Its role here is the cap the theory-tree
    method asks for: it fixes the search space. Every construction through the origin whose control is divisibility
    of one integer is now closed by one kernel law and need not be reopened by instance. It also names the three kinds
    of control left (section 4).

## 6. Constraints and open items

### 6.1 The constraint added (C46, PROVED, K114; in `line_S_construction.md` section 14)

C46. For M >= 361 and 0 < K < M^2 some gear p with p^2 <= M does not divide K [KERNEL `cap`]. If every prime
5 <= p <= n divides K > 0 and n >= 19, then K >= (n + 1)^4 [KERNEL `cap_four`]. A statement through the origin whose
controlled set is the prime divisors of one integer K certifies no column with a member M >= 361 unless
K >= (floor(sqrt M) + 1)^4. Lifts, home images and their compositions certify nothing (`cap_lift`, `cap_le`,
`cap_union`). A statement must control the carry by a set that is not the divisors of one integer below M^2, and say
which: a residue-avoiding run (the window; the run-bound route), a class-controlled member, or primality (restated).

The next statement must respect C1 to C46, with C19, C26, C39 to C41, C44, C45 and C46 most in play.

### 6.2 Open items

- **Closed here:**
  - the record points (S173 check, strict leg-prime law);
  - CAP and its instances (K114, PROVED);
  - the goal tests of 48-i(i), 48-i(ii), 48-ii(i) and 48-ii(ii), all failing;
  - C46.
- **Measurement with no structural content:**
  - the class spread of the carry's closing gears (2.1);
  - the carry mass table and the not-twin shares (2.2);
  - the forced-gear list 5..97 (2.3);
  - the threshold counts of CAP (333 failing M; 0 exceptions to 1002000).
- **The open statement restated:**
  - a positive twin share among q-open columns at every level (2.2, counterpoint);
  - the primality of both members as the carry's control;
  - from S172 and S173: FOLD, ORUN, the real ray's open column in (q, q^2] at some q, the sign margin on the ray, the
    coupling count on the ray, windowFree.
- **Open on the part alone:**
  - RFW and ORB (OPEN, the run-bound route, not aimed at);
  - ZLO(6) (pre-registered, OPEN, an instance);
  - the class-controlled carry. Exact statement to build: a construction through the origin whose members have every
    prime divisor in a class forced by the construction (the leg classes +-1 mod 2 * 3^(j+1), K85, K58), read
    against C46. CAP does not apply to it, so the carry of such a member is controlled by its class and its size
    alone. An attack: read which constructions on the record force the class of every prime divisor of a member at a
    growing level (the towers, K73 and K111; the A_v points), and whether any of them keeps its members below the
    square of the least prime of the class. That is the one form of control C46 leaves open apart from the run and
    primality.

## 7. Files

- `session174.md` (this file); `session174a.py` with `session174a_out.txt`; `session174_axioms.txt` (the audit).
- Kernel: `proofs/LineSK114Cap.lean` (new; olean written); `proofs/LineSAxioms.lean` (import and 7 print lines).
- `session173.md` (2.2 and its findings line, strict; section 9, record); `unstick_S.md` (section 48 record note;
  section 49); `line_S_construction.md` (C45 strict leg-prime law; section 13 note; session line; C46); `STATE.md`;
  `TREE.md`.
- No build log in work/S.

## 8. Record (S175)

- The manager checked session 174 independently (`session175.md` section 1).
  - Checked: the commit (640a6e0); the rebuild of `LineSK114Cap.lean` alone (exit 0, empty log); the manager's own
    audit of the seven theorems; the rebuild of `LineSAxioms.lean` (1471 lines, 0 sorryAx, no difference from
    `session174_axioms.txt`); the 333 failing M and the worst M per floor(sqrt M) = 19..1000; P(17), P(19) and the
    consecutive-prime ratio 1.2609 up to 10^5; the LIFT and HOME least uncontrolled gears; the 16 forced gears; the
    carry mass 2.708 against 2.823; y = 243.
  - Not checked: the class spread 49/162 (2.1); the band-range limit 0.811; the 30 instances of 48-ii(ii); the text of
    section 13 of `line_S_construction.md` and the STATE.md edits.
- The tower size test (record point 2 of S175): class plus size certifies a tower column only at T(3) = 18 and
  T(6) = 198. This is the kernel law K89 `window_tower` (`session175.md` 2.1).
- The class lemma (record point 3 of S175), PROVED in `session175.md` 2.0: class control at Q forces Q | u (C47).
- Sessions since the kernel last moved: 0 after this session (K114); session 175 writes no kernel file.
