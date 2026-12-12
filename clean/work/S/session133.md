# Session 133, line S: the aligned center, and whether alignment carries

Parent: session 132 (`session132.md`). Session 132 proved that a law reading one member at a time through a fixed
modulus cannot tell the line from its non-twin centers. It named the aligned center as the one incidence that reads
both members at once. This session:
- puts the general aligned form in the kernel;
- asks one question: does alignment carry from one center to another by a step of the construction, or is each
  alignment separate?

## 0. Record points from the check of session 132

Applied to `session132.md`:
- Section 5, the sentence "There is no law of the construction that clears a growing range of gears from both members
  of a line center at no size cost", is labelled WRITTEN, with its scope: a survey of the laws listed from K50-K93. It
  is not a kernel statement about every possible law.
- `stackCover` and `stack_witness` take X as any integer. The form with bases X = 6n holds by one more remainder step
  (CRT adds X = 0 mod 6, since m and q are prime to 6). That step is WRITTEN, not kernel. Both forms are named in the
  section 3.1 table and in L93.5.
- Section 3.2, A3 (b): the three Bertrand primes have product above x^3/64, not x^3/512. The weaker bound is still
  valid and the conclusion stands. The peer's check is recorded: the product of the gears up to x exceeds (x + 1)^2
  from x = 11 on, checked to x = 2000.
- DC (b) has prior art (Lucas-Lehmer type tests for A * 3^n -+ 1: Williams 1972; Berrizbeitia and Berry 1999). It is a
  test for a given center, not a step that makes centers, and is replaced by the carry question below.
- DC (a): `congr_deep` (K89) is its forward half with no window bound. `twin_congr` is the converse for prime members.
  The converse for composite deep members is J1 here.

The peer rebuilt LineSK93Gears (294 lines, 20 theorems, 2 definitions, exit 0) and the audit through K93 (1183 lines,
0 errors). It reproduced Q1-Q4 and the closed form for T^k(6) at k = 1..4. It counts the twin centers in the window of
scale j, for j = 1..9, as 6, 8, 14, 26, 61, 127, 316, 789, 1930.

### 0.1 Record points from the check of this session (applied in session 134)

- The peer rebuilt LineSK94Carry (509 lines, 39 theorems, 2 definitions, exit 0) and the audit through K94 (1222
  lines, 0 errors, 0 sorryAx), and reproduced R1-R4 by a direct count of bases. Its fresh-or-carried check (M = 18w,
  w <= 1500, tower values set aside): T(M) aligned at level 2 for 9 of 139 twin centers and 97 of 1351 other centers,
  against 12.9 and 135.1 expected from independent classes. This agrees with the adjudication in section 6.1.
- The J2 statement of the brief, "twin iff aligned at some k with M + 1 < F_k^2", was the brief's own; `twin_out`
  refutes it as stated.
- Labels added in place: the M + 1 side of the inherit case (L94.3), the "M mod K_c" sentence as a reading (L94.3),
  the level formula and base counts (L94.2), and "no step does both" (section 4) as WRITTEN.
- Prior art for the ray added in section 2.1 (covering sets).

## 1. Definitions

- Center M = 6w, members M - 1 and M + 1, T(x) = x^3 - 3x, F_k = 6 * 3^k - 1, as before.
- **Aligned at level k**: some integer X has (M^2 - 1) | T^k(X) - M. One base carries M - 1 on its left leg and
  M + 1 on its right leg at level k. Kernel: `aligned k M`.
- **Level** of M: the largest k at which M is aligned.
- **Depth** of a prime q >= 5: d(q) = v_3(q^2 - 1) - 1, the largest k with 3^(k+1) | q - 1 or q + 1.
- **Support** of M: the set of primes dividing M^2 - 1.
- **Carry**: a map c on centers, given by a step of the construction, with a rule k -> k' on levels, such that M
  aligned at k gives c(M) aligned at k'.
- A carry **makes** when, in addition, a twin center M gives a twin center c(M) > M, under a hypothesis on M that
  does not itself say that c(M) is a twin center.
- The steps read as candidate carries:
  - the tower step M -> T(M);
  - the ray step M -> 3M;
  - the mirror M -> -M;
  - the doubling M -> M^2;
  - the slot shift (K82);
  - the composition of columns (cplus, K55);
  - the edge n -> n' (`succEdge`, K68).

## 2. Pre-registration

### 2.1 Theory

- **J1.**
  - Alignment is a factor condition. Each prime of the support must be deep at k.
  - The construction supplies the base prime by prime: `deep_member` gives a root of T^k(X) = 1 modulo a deep prime.
  - The root is simple: the derivative of T^k is a product of factors 3(T^i(X)^2 - 1). A prime dividing one factor
    would send the tower to -+2 and make T^k(X) = -+2, not 1. So the root lifts to every power of the prime.
  - CRT joins the primes, and the sign symmetry T^k(-X) = -T^k(X) moves a root from one leg to the other.
  - So J1 holds for composite deep members, prime powers included, with no size condition.
- **J2.**
  - A product of numbers that are +-1 mod 3^(k+1) is +-1 mod 3^(k+1). So a deep member is +-1 mod 3^(k+1).
  - Since 3 | M, M - 1 is 2 mod 3, so it is -1 mod 3^(k+1), and 3^(k+1) | M.
  - So the level of a center is at most v_3(M) - 1: the ray position caps the level.
  - A twin center reaches the cap: its members are their own primes, with q - -+1 = M.
  - In general the level is min over the support of d(q), capped by v_3(M) - 1.
  - "Twin iff aligned at some k with M + 1 < F_k^2" is two statements:
    - the backward one is K89 (`congr_deep` with `deep_prime`), for every M;
    - the forward one fails, because a twin center sits at level v_3(M) - 1 and most twin centers are larger than
      F_(v_3(M) - 1)^2. The smallest instance: M = 42.
- **J3, support.** The alignment of a center is a property of its support. For a step c given by an integer
  polynomial, c(M) = c(+-1) mod (M -+ 1). So:
  - **Inherit**: if c(1)^2 = 1 (or c(-1)^2 = 1), then M - 1 (or M + 1) divides c(M)^2 - 1. The image's support
    contains M's prime, and a prime member of M then divides a member of c(M). The image is not a twin center unless
    its member equals that prime. Mirror and doubling are here.
  - **Fresh**: otherwise every prime shared by the two supports divides the fixed integer
    (c(1)^2 - 1)(c(-1)^2 - 1). The image's alignment is decided by primes M does not have. Tower (constant 9) and
    ray (constant 64) are here.
  - A step that carries a twin center's support makes no twin. A step whose image could be a twin reads M only
    through a fixed modulus: the A1 boundary of session 132.
- **J3, by step.**
  - Tower: c(M) = T(M) is aligned at level 1 with base M itself (trivially, for every M). It is aligned at k + 1
    when M = T^k(X) exactly. For an aligned M that is not a tower value, the level of T(M) is decided by its fresh
    support. v_3(T(M)) = v_3(M) + 1, and T(M) ~ M^3 leaves the floor square.
  - Ray: the support is fresh, the cap rises by one, and the size stays under the floor square: M + 1 < F_k^2 gives
    3M + 1 < F_(k+1)^2. Prior art for the ray, one line: covering sets for k * b^n -+ 1 (Sierpinski and Riesel for
    base 2; Brunner, Caldwell, Krywaruczenko and Lownsdale 2009 for every base; Brier for both signs at once), of which
    `ray_cover` (K88) is an instance for the pair of members.
  - Mirror: the same support, level and size. It is no step forward.
  - Doubling: (M^2)^2 - 1 = (M^2 - 1)(M^2 + 1). The left member of M^2 is the product of M's members, so it is deep
    at k iff M is aligned at k. The right member M^2 + 1 is fresh. M^2 is never a twin center.
  - Composition: a product of deep numbers is deep, so depth carries to the composed member, which is composite.
  - Slot shift: a reading inside one leg pair, not a map between centers.
- **J4.** An edge n -> n' has the twin center 6n' aligned at the edge level. Its definition contains "n' is a twin
  base", so as a carry it restates its conclusion. "Every twin base has an edge" follows from the box (levelFree n
  for every n >= 1) and gives unboundedly many twin bases (`succ_unbounded`). It is a different statement from the
  box: it moves the base at each step and fixes no tower.

### 2.2 Statements, with what K50-K93 decide first

| id | statement | K50-K93 | prediction |
|---|---|---|---|
| J1 | 6 \| M: aligned at k iff deepTwin k M | forward: `congr_deep`. Converse for prime members: `twin_congr`. Composite deep members: not decided | PROVED in the kernel for every M with 6 \| M (Hensel for prime powers, CRT) |
| J2 (a) | aligned at k implies 3^(k+1) \| M; level <= v_3(M) - 1 | not stated | PROVED |
| J2 (b) | twin center: aligned at k iff 3^(k+1) \| M, so level = v_3(M) - 1 | `twin_congr` gives one direction for M = 6 * 3^j w | PROVED |
| J2 (c) | aligned at k and M + 1 < F_k^2 gives a twin center, for every M | decided: `congr_deep` with `deep_prime` (K89), no window hypothesis beyond the size inequality itself | PROVED (restated in the kernel as one theorem) |
| J2 (d) | a twin center is aligned at some k with M + 1 < F_k^2 | not decided | FALSE AS STATED at M = 42 (41, 43 prime; level 0; 43 >= 25) |
| J3 | the step table of section 2.1 | `tower_deep`, `strike_step`, `window_carry`, `double_member`, `cplus_spec`, `slot_shift` are pieces; the support dichotomy is not stated | PROVED: support laws for a general polynomial step, tower, ray, doubling and mirror; doubling never a twin |
| J4 | (a) an edge's target is aligned at the edge level; (b) the box gives an edge from every base n >= 1; (c) "every twin base has an edge" is not the box restated | `succEdge`, `succ_unbounded`, `edge_three`, `level_base` | (a), (b) PROVED. (c) WRITTEN |

### 2.3 Computed predictions (Part 2), each able to fail

Centers M = 18w, w = 1..60 (M <= 1080).

- **R1.** Exactly 16 of the 60 are aligned at level 1:
  - the 12 twin centers, w = 1, 4, 6, 10, 11, 15, 24, 29, 45, 46, 49, 59;
  - 4 composite centers, w = 20 (359, 19^2), 35 (17 * 37, 631), 39 (701, 19 * 37) and 56 (19 * 53, 1009).
  This is refuted by any other list.
- **R2.** Every center aligned at k has 3^(k+1) | M, and every twin center has level exactly v_3(M) - 1. 0 exceptions.
- **R3.** A base X mod M^2 - 1 with T(X) = M mod M^2 - 1 exists exactly at the 16 aligned centers. The number of such
  classes is 3^(omega(M^2 - 1)): three roots for each prime of the support (the three pairs {u, 1/u} of order 18).
- **R4.** The images of the 16:
  - **Tower T(M).**
    - All 16 are aligned at level 1 (base M).
    - Exactly 3 are aligned at level 2: M = 18 = T(3), 198 = T(6) and 702 = T(9), the tower values among them.
    - The support of T(M) is coprime to that of M in all 16.
  - **Ray 3M.**
    - Supports coprime in all 16.
    - Aligned at level 1: point 3, range [1, 7].
    - Aligned at level 2: point 2, range [0, 4].
    - A prime member of 3M is deep at v_3(3M) - 1 >= 2, so every twin image is aligned at 2.
  - **Doubling M^2.**
    - The left member is M^2 - 1 in all 16.
    - Never a twin center.
    - Aligned at level 1: point 3, range [1, 7], led by the centers where M^2 + 1 is prime. When 9 | M, a prime
      M^2 + 1 is 1 mod 3^(2 v_3(M)).
    - Aligned at level 2: 0 or 1; only M = 270 and 810 can qualify, since 5 | M^2 + 1 for M = 108, 432.

### 2.4 Scorecard

| id | prediction | result |
|---|---|---|
| J1 | PROVED | PROVED: `aligned_iff_deep` |
| J2 (a)-(c) | PROVED | PROVED: `deep_mod`, `aligned_three`, `twin_level`, `aligned_twin` |
| J2 (d) | FALSE AS STATED at 42 | FALSE AS STATED: `twin_out` |
| J3 | support laws PROVED | PROVED: `poly_support`, `poly_inherit`, `inherit_twin`, `fresh_twin`, the step laws, and three instances (`tower_drop`, `ray_drop`, `double_drop`) |
| J4 | (a), (b) PROVED, (c) WRITTEN | as predicted: `edge_aligned`, `box_edge`; (c) written |
| R1 | 16: 12 twins + w = 20, 35, 39, 56 | held exactly |
| R2 | 0 exceptions | held: 0 |
| R3 | roots exactly at the 16; 3^omega classes | held: 0 exceptions (9 roots at the twins and at w = 20; 27 at w = 35, 39, 56) |
| R4 tower | 16 at level 1; exactly 3 at level 2; supports coprime | level 1: 16, held. Supports coprime: 16 of 16, held. Level 2: **5, refuted** (the extra two are M = 108 and 270; section 6.1) |
| R4 ray | coprime; level 1 in [1, 7]; level 2 in [0, 4] | held: coprime 16 of 16; level 1: 1; level 2: 1 (810 = 3 * 270, a twin center) |
| R4 doubling | never twin; level 1 in [1, 7]; level 2 in {0, 1} | held: never twin; level 1: 3 (180, 270, 630); level 2: 1 (270) |

## 3. Results

### 3.1 Kernel: LineSK94Carry

The file imports LineSK93Gears and has 509 lines, 2 definitions (`aligned`, `tdr`) and 39 theorems.
- The first build failed at two places: a `simp` that left `IsCoprime 1 p`, and a `pow_succ` that rewrote the wrong
  power. The second build was clean (exit 0, empty log).
- The audit through K94 has 1222 lines, 0 errors and 0 sorryAx.
  - 28 of the new theorems use propext, Classical.choice and Quot.sound.
  - 10 use only propext and Quot.sound.
  - 1 uses only propext.

| part | theorems |
|---|---|
| J1 | `aligned_iff_deep`: for 6 \| M, aligned at k iff deepTwin k M, no size condition. Steps: `deep_mul`, `deep_natAbs`, `tc_expand` (T^j(a + t) = T^j(a) + t * tdr j a + t^2 K), `tdr_coprime` (the derivative product is prime to a prime p >= 5 dividing T^j(x) - 1), `hensel_step`, `hensel_pow`, `prime_root` (from `deep_member`), `deep_root_nat` (prime powers and CRT), `deep_root`, `deep_root_neg` |
| J2 | `deep_mod_nat`, `deep_mod`: a deep number is +-1 mod 3^(k+1). `aligned_three`: 3 \| M and M - 1 deep at k give 3^(k+1) \| M. `twin_level`: for a twin center, deepTwin k M iff 3^(k+1) \| M. `aligned_twin`: aligned at k and M + 1 < F_k^2 give a twin center. `twin_out`: 41 and 43 are prime, and every level k at which 42 is aligned has F_k^2 <= 43 |
| J3, all polynomial steps | `poly_support`: a prime dividing M^2 - 1 and c(M)^2 - 1 divides (c(1)^2 - 1)(c(-1)^2 - 1). `poly_inherit`: c(1)^2 = 1 gives M - 1 \| c(M)^2 - 1. `not_prime_of_dvd`. `inherit_twin`: M - 1 prime, c(1)^2 = 1 and members of c(M) larger than M - 1: c(M) is not a twin center. `fresh_twin`: M a twin center whose members exceed the constant (c(1)^2 - 1)(c(-1)^2 - 1) != 0: the supports of M and c(M) are coprime |
| J3, tower | `tower_square`: T(M)^2 - 1 = 3 + (M^2 - 1)^2 (M^2 - 4). `tower_coprime` (3 \| M). `tower_three_up`: 3^(a+1) \| M gives 3^(a+2) \| T(M). `tower_value_aligned`: T^k(X) is aligned at k by its own base. `tower_drop`: 432 is aligned at 2 and T(432) is not (359 \| T(432) - 1, 359 = 8 mod 27) |
| J3, ray | `ray_square`: (3M)^2 - 1 = 9(M^2 - 1) + 8. `ray_coprime` (2 \| M). `ray_three`. `ray_window`: M + 1 < F_k^2 gives 3M + 1 < F_(k+1)^2. `ray_drop`: 18 is aligned at 1 and 54 is not (5 \| 55) |
| J3, doubling | `double_deep`: deepTwin k (M^2) iff deepTwin k M and M^2 + 1 deep at k. `double_coprime` (2 \| M). `double_not_prime`: \|M\| >= 3 gives M^2 - 1 not prime. `double_drop`: 18 aligned at 1, 324 not (5 \| 325) |
| J3, mirror and composition | `aligned_neg`: aligned k (-M) iff aligned k M. `deep_mul`: depth of a product is depth of both factors (the composition of columns, `cplus_spec`) |
| J4 | `edge_aligned`: an edge n -> n' at level k (n >= 1) has 6n' aligned at k. `box_edge`: levelFree n for every n >= 1 gives, for every n >= 1, an edge n -> n' |

### 3.2 The decisions

- **J1. PROVED** (`aligned_iff_deep`).
  - The forward half is `congr_deep` (K89). The converse is new for composite deep members, prime powers included.
  - Mechanism, prime by prime:
    - A deep prime p carries a root of T^k(X) = 1 (`prime_root`, from `deep_member`).
    - The root is simple. The derivative of T^k at X is tdr k X, the product of the factors 3(T^i(X)^2 - 1) for
      i < k. If p divided one factor, T^i(X) would be +-1 mod p, so T^(i+1)(X) = -+2 and the tower would stay at -+2
      (T(2) = 2, T(-2) = -2). Then T^k(X) = -+2, and p would divide 3 or 1 (`tdr_coprime`).
    - A simple root lifts from p^e to p^(e+1) by one Newton step: b = a - p^e c u, with u the inverse of the
      derivative mod p (`tc_expand`, `hensel_step`, `hensel_pow`).
  - CRT joins the prime powers (`deep_root_nat`). The sign symmetry T^k(-X) = -T^k(X) puts a root on the right leg
    (`deep_root_neg`). CRT joins the two members, which are coprime (3a(6a - 1) + (1 - 3a)(6a + 1) = 1).
  - Prior art: Hensel's lemma for a simple root.
- **J2.**
  - **(a) PROVED.**
    - A deep number is +-1 mod 3^(k+1) (`deep_mod`), since the classes +-1 are closed under products.
    - The member M - 1 is 2 mod 3, so it is -1 mod 3^(k+1), and 3^(k+1) \| M (`aligned_three`).
    - The level of a center is at most v_3(M) - 1. The position of M on its ray caps the level. In the language of
      session 131, a center of the ray of scale j cannot be aligned above level j.
  - **(b) PROVED** (`twin_level`). A twin center is aligned at exactly the levels k <= v_3(M) - 1. Its level is
    v_3(M) - 1, the cap.
  - **(c)** "Aligned at k with M + 1 < F_k^2 gives a twin center" is decided by K89 (`congr_deep` with
    `deep_prime`) for every M. No window hypothesis enters beyond the size inequality itself, which is the
    statement. It is restated as one theorem, `aligned_twin`.
  - **(d) FALSE AS STATED**: "a twin center is aligned at some k with M + 1 < F_k^2".
    - Instance (`twin_out`): M = 42. Here 41 and 43 are prime, v_3(42) = 1, so the level is 0 and F_0^2 = 25 <= 43.
    - Every twin center with M + 1 >= F_(v_3(M) - 1)^2 is an instance. These are the twin centers outside the window
      of their own scale.
    - The statement that holds: a center is a twin center iff it is aligned at the cap v_3(M) - 1 and its support
      has exactly two primes, each to the first power. The root count cannot see the exponent: w = 20 (359, 19^2) has
      9 roots, like a twin center.
  - **The level in general:**
    - level(M) = min over the support of d(q) = v_3(q^2 - 1) - 1, for M with 6 \| M (J1 with the definition of deep);
    - level(M) <= v_3(M) - 1, with equality at the twin centers;
    - check R2: 0 exceptions over the 60 centers.
- **J3.** Section 4 gives the step table. The decision: no listed step carries alignment from M to the image at the
  same or a higher level, except the tower step at tower values. That exception is `tower_value_aligned`: the image
  T^(k+1)(X) is aligned by its own base, whatever M's own alignment.
  - The instances `tower_drop`, `ray_drop` and `double_drop` show the level falling.
  - No step sends a twin center to a twin center under a hypothesis on M that does not restate the conclusion.
- **J4.**
  - **(a)** An edge's target 6n' is a twin center aligned at the edge level (`edge_aligned`).
  - **(b)** The box gives an edge from every base n >= 1 (`box_edge`). In fact it gives infinitely many: levelFree
    gives rows at unboundedly many levels, and `col_size` puts them at unboundedly large columns.
  - **(c)** "Every twin base has an edge" is a different statement from the box (WRITTEN).
    - The edge's definition contains "n' is a twin base", so as a carry the edge restates its conclusion. It is not
      a carry that makes.
    - The box implies the edge statement (b), and the edge statement implies unboundedly many twin bases
      (`succ_unbounded`).
    - The edge statement fixes no tower. It moves the base at each step, so a chain of edges visits a new tower each
      time and gives no levelFree n for any fixed n. Nothing in K68, K75 or K83 derives levelFree from it.
    - It lies between the box and the twin statement. K68 (`succ_unbounded`) and K83 (`level_base`) decide its two
      neighbours, not the statement.

### 3.3 Part 2 (session133b_out.txt, every table in full there)

- **Table A** gives the 60 centers 18w with both members fully factored, v_3(M), the cap v_3(M) - 1, the level,
  aligned at 1, twin, and the number of bases X mod M^2 - 1 with T(X) = M.
- **R1.** Aligned at level 1: 16 centers, w = 1, 4, 6, 10, 11, 15, 20, 24, 29, 35, 39, 45, 46, 49, 56, 59.
  - The twin centers are the 12 at w = 1, 4, 6, 10, 11, 15, 24, 29, 45, 46, 49, 59. They are all the twin centers
    among the 60.
  - The 4 composite ones are 360 (359, 19^2), 630 (17 * 37, 631), 702 (701, 19 * 37) and 1008 (19 * 53, 1009).
    - 702 = T(9) is a tower value; 360, 630 and 1008 are not.
    - All four lie above F_1^2 = 289.
- **R2.** 0 exceptions: no level above the cap, and every twin center at its cap. Levels of the twin centers:
  - 1 at w = 1, 4, 10, 11, 29, 46, 49, 59;
  - 2 at w = 6, 15, 24;
  - 3 at w = 45 (810).
- **R3.** 0 exceptions. A base exists exactly at the 16 aligned centers, with 3^omega(M^2 - 1) classes: 9 at the twin
  centers and at 360, and 27 at 630, 702 and 1008.
- **R4.** The images of the 16 aligned centers:

| step | aligned at 1 | aligned at 2 | twin images | supports coprime to M's |
|---|---|---|---|---|
| tower T(M) | 16 | 5 (M = 18, 108, 198, 270, 702) | 0 | 16 of 16 |
| ray 3M | 1 (810) | 1 (810) | 1 (810) | 16 of 16 |
| doubling M^2 | 3 (180, 270, 630) | 1 (270) | 0 | 0 of 16 (the left member is M^2 - 1) |

- **Doubling.**
  - In all 16, the depth of the left member at each k = 0..4 equals the alignment of M at k: 0 exceptions.
  - At 180 and 270, M^2 + 1 is prime (32401 and 72901), with depth 3 and 5. Each equals 2 v_3(M) - 1, as predicted
    for a prime M^2 + 1 with 9 \| M.
- **Identities.** `tower_square` and `ray_square` hold at all 60 centers (0 exceptions).
- **Factorization cap.** None. Every factorization is complete, the tower images included: up to 1.2 * 10^9.

## 4. Mechanism (Part 3)

**The support.** By J1 a center's alignment is the depth of its support, the primes of M^2 - 1. An integer
polynomial step c has c(M) = c(1) mod (M - 1) and c(M) = c(-1) mod (M + 1). So the image's support meets M's support
in one of two ways:
- **inherit**: when c(+-1)^2 = 1, a member of M divides c(M)^2 - 1 (`poly_inherit`);
- **fresh**: otherwise, only in primes of the fixed integer K_c = (c(1)^2 - 1)(c(-1)^2 - 1) (`poly_support`).

| step | c(1), c(-1); K_c | support of image | what decides the level of the image | cap v_3 | size against the floor square of the new level |
|---|---|---|---|---|---|
| tower M -> T(M) | -2, 2; K = 9 | fresh: T(M)^2 - 1 = 3 + (M^2 - 1)^2 (M^2 - 4) | the depth of the primes of T(M)^2 - 1. Forced at k + 1 exactly when M = T^k(X) (`tower_value_aligned`); otherwise free (`tower_drop`) | +1 (`tower_three_up`) | T(M) is about M^3 against F_(k+1)^2 = about 9 F_k^2: it leaves the square. `window_tower`: only 18 = T(3) and 198 = T(6) lie inside |
| ray M -> 3M | 3, -3; K = 64 | fresh: (3M)^2 - 1 = 9(M^2 - 1) + 8 | the depth of the primes of 9M^2 - 1 (`ray_drop`) | +1 (`ray_three`) | stays: M + 1 < F_k^2 gives 3M + 1 < F_(k+1)^2 (`ray_window`) |
| mirror M -> -M | -1, 1; K = 0 | the same | the same (`aligned_neg`) | the same | the same |
| doubling M -> M^2 | 1, 1; K = 0 | inherits all of M's support as the left member M^2 - 1; the right member M^2 + 1 is fresh (`double_coprime`) | min of M's level and the depth of M^2 + 1 (`double_deep`) | x2 | never a twin center (`double_not_prime`) |
| composition (cplus) | (a product of members) | the union of supports | the minimum depth (`deep_mul`) | | the composed member is composite |
| slot shift (K82) | a reading inside one leg pair: the opposite member divides the opposite leg iff it divides the cofactor column (`opposite_slot`) | | | | |
| edge (K68) | a relation, not a map | the target's members are twin by definition | at least the edge level (`edge_aligned`) | | |
| divisor walks (K56, K66) | steps from a column to the divisors of its mirror value (`step_iff_dvd`) | inside the support | from a twin column a walk reaches only itself, its mirror and 0 (`top_tree`) | | |

- **Steps that raise the level:** the tower step, at tower values only.
- **Steps that keep the size under the floor square:** the ray step (and the mirror).
- **No step does both.** WRITTEN over the listed steps, like the Part 4 decision; the kernel holds the support laws
  and the step laws. The only places where they meet are the two bases X = 3, 6 at level 1, through `window_tower`.
- The ray is the one window-keeping step that raises the cap. Its image's level is decided by a support that M does
  not have (`ray_coprime`).

## 5. The converging question (Part 4)

| candidate | exact hypothesis | holds for unboundedly many centers? | conclusion | decision |
|---|---|---|---|---|
| tower on tower values | M = T^k(X) | yes | T(M) aligned at k + 1 | aligned at a higher level, but outside the floor square except at T(3) and T(6) (`window_tower`). Above the square, alignment does not give a twin center: 702 = T(9) is aligned and composite, and T(18) - 1 = 53 * 109 |
| ray on aligned centers | M aligned at k | yes | 3M aligned at k + 1? | no: `ray_drop`. The supports are coprime (`ray_coprime`). The size stays under the floor square (`ray_window`), but the level does not carry |
| any integer polynomial step c (every composition of tower, ray, mirror and doubling is one) | M a twin center | yes | c(M) a twin center? | inherit (c(1)^2 = 1): no, `inherit_twin`. Fresh: the supports are coprime beyond K_c (`fresh_twin`), so M's twin property reaches c(M) only through M mod K_c. That is a fixed-modulus read, which the line without its twin centers shares (A1, `d_classes`) |
| divisor walks (the owner's mirror walks) | any | yes | a twin column reaches a larger twin column? | no: walks move inside the support, and a twin column reaches only itself, its mirror and 0 (`top_tree`) |
| edge | twin base n with an edge | the edge statement itself | n' a twin base | restates its conclusion (definition of `succEdge`) |

**Decision: there is no step of the construction, and no composition of the listed steps, that makes.** WRITTEN as a
decision over the listed steps, with the support laws PROVED for every integer polynomial step.

**The exact object that stops it: the support of the image against the support of M.**
- Alignment is the depth of the support (J1). A step carries alignment only by carrying support.
- A step that carries the support of a twin center puts a member of M inside a member of the image, so the image is
  composite (`inherit_twin`).
- A step whose image can be a twin center has a fresh support, coprime to M's outside the fixed integer K_c
  (`fresh_twin`).
- The construction's one unconditional source of alignment is the tower value. It is aligned at every level k by its
  own base, and it lies above F_k^2 except at T(3) and T(6).
- With J1, the window statement reads: for unboundedly many k, a center below F_k^2 is aligned at k (`window_deep`
  with `aligned_iff_deep`). The box asks more.

**What remains for the box.** It is unchanged: levelFree n for every base n >= 1. The alignment form of windowFree
is the line's narrowest restatement. Alignment above the floor square is abundant and does not certify a twin center.

**Next test on that object, RS (ray supports).**
- The ray is the one step that keeps the floor square and raises the cap. Positions i < j of the ray of M share only
  primes of 9^(j - i) - 1, since (3^d M)^2 - 1 = 9^d (M^2 - 1) + (9^d - 1).
- So the support of position j splits into:
  - recurring primes: q \| 9^d - 1 for the distance d to an earlier position, with period ord_q(9), a fixed-modulus
    read of M (`ray_period`, K92);
  - first-appearance primes.
- (a) Prove the ray support law in the kernel for every d.
- (b) Decide whether the depth of the first-appearance primes at position j is fixed by anything in the construction
  that M carries.
- Prediction: no. The first appearance of q is a class condition on M mod q, and the depth is q mod 3^(k+j+1). These
  are two coordinates of q that no step joins.
- Refutation: a law of the construction that forces the first-appearance primes of 3^j M to be deep at k + j, for
  unboundedly many j, from a property of M.

## 6. Counterpoints and adjudications

1. **R4, tower level 2: predicted exactly 3, found 5.**
   - The extra two are M = 108 and M = 270, twin centers of level 2 (v_3 = 3). Their images are aligned at level 3:
     - T(108) - 1 = 971 * 1297, with 971 = -1 and 1297 = 1 mod 81, and T(108) + 1 = 1259389 is prime;
     - T(270) - 1 = 4049 * 4861, both +-1 mod 81, and T(270) + 1 = 19682191 is prime.
   - Counterpoint: this looks like the tower step carrying alignment from level 2 to level 3.
   - Adjudication:
     - The images' supports are coprime to M's (`tower_coprime`).
     - A prime member of any center C is deep at v_3(C) - 1 automatically (the `twin_level` argument), and
       v_3(T(M)) = v_3(M) + 1 (`tower_three_up`). So a prime T(M) + 1 sits at the cap, and the composite T(M) - 1
       reached it through its own two factors.
     - The other two twin centers of level >= 2 among the 16, 432 and 810, have tower images at level 1. For 432 this
       is in the kernel (`tower_drop`).
     - The prediction "exactly 3" is FALSE AS STATED at M = 108 and 270. The law stands that the tower step forces
       alignment only at tower values. The extra alignments are fresh, not carried.
2. **J1 as "the factor condition restated".**
   - Counterpoint: J1 says alignment is a factor condition, so it adds nothing.
   - Adjudication: it is the statement that every deep support has a base, by construction, with no size condition.
     It turns alignment into a property of the support, and that is what makes the support the carried object in
     Part 4. Without J1 the composite aligned centers (360, 630, 702, 1008) would have no base on record; the check
     finds their 9 or 27 bases (R3).
3. **J2 (d) and the window rule.**
   - Counterpoint: the refutation at 42 uses the window.
   - Adjudication: the statement decided was the brief's, "twin iff aligned at some k with M + 1 < F_k^2". It is not
     a requirement of the line, and the instance refutes that statement only. The law that holds for every twin
     center is `twin_level`, with no size condition.
4. **The doubling carries depth.**
   - Counterpoint: `double_deep` is a carry: M aligned at k gives the left member of M^2 deep at k.
   - Adjudication: it is the one exact carry of the session. It carries the support itself, so the carried member is
     the composite (M - 1)(M + 1) (`double_not_prime`). It is the inherit case of `poly_support`.
5. **Steps that are not polynomials in M.**
   - Counterpoint: the support laws cover integer polynomial steps only. A step through the base X of M (for example
     X -> T^(k+1)(X)) is not one.
   - Adjudication: such a step lands on a tower value, which is aligned by its own base and lies above the floor
     square (`window_tower`). Divisor walks stay inside the support (`top_tree`). Both are recorded in the Part 4
     table. A step of another kind would be a new object, and none is on record.

## 7. Laws (session 133)

- **L94.1 (J1).** For 6 \| M, M is aligned at k iff both members are deep at k, with no size condition. PROVED:
  `aligned_iff_deep` (Hensel: `tdr_coprime`, `hensel_pow`; CRT: `deep_root_nat`).
- **L94.2 (J2).**
  - The level formula, level(M) = min over the support of v_3(q^2 - 1) - 1, and the base counts (3^omega at level 1,
    9^omega at level 2) are WRITTEN (from J1 and the definition of deep) and computed (R2, R3, and the peer's direct
    count of bases), not kernel theorems.
  - A deep number is +-1 mod 3^(k+1), and alignment at k forces 3^(k+1) \| M. PROVED: `deep_mod`, `aligned_three`.
  - A twin center has level v_3(M) - 1. PROVED: `twin_level`.
  - Aligned with M + 1 < F_k^2 gives a twin center. PROVED: `aligned_twin`.
  - "A twin center is aligned at some k with M + 1 < F_k^2" is FALSE AS STATED at 42 (`twin_out`).
- **L94.3 (J3, supports).** For an integer polynomial step c, the image's support meets M's either by inheriting a
  member (c(+-1)^2 = 1, and then no twin image with larger members) or only in primes of (c(1)^2 - 1)(c(-1)^2 - 1).
  PROVED: `poly_support`, `poly_inherit`, `fresh_twin`. The inherit case is in the kernel on the M - 1 side
  (c(1)^2 = 1: `inherit_twin`). The M + 1 side (c(-1)^2 = 1) is WRITTEN: the same argument with M + 1 and c(-1).
  - "M's twin property reaches c(M) only through M mod K_c" is a reading of `fresh_twin`, WRITTEN. The kernel
    statement says only that the two supports are coprime.
- **L94.4 (J3, steps).**
  - Tower: fresh support, cap +1, aligned at k + 1 at tower values only. PROVED: `tower_square`, `tower_coprime`,
    `tower_three_up`, `tower_value_aligned`, `tower_drop`.
  - Ray: fresh support, cap +1, keeps the floor square. PROVED: `ray_square`, `ray_coprime`, `ray_three`,
    `ray_window`, `ray_drop`.
  - Doubling: inherits M's support as the left member and is never a twin center. PROVED: `double_deep`,
    `double_coprime`, `double_not_prime`, `double_drop`.
  - Mirror: PROVED, `aligned_neg`.
  - Composition: PROVED, `deep_mul`.
- **L94.5 (J4).**
  - An edge's target is aligned at the edge level. PROVED: `edge_aligned`.
  - The box gives an edge from every base n >= 1. PROVED: `box_edge`.
  - "Every twin base has an edge" lies between the box and the twin statement: WRITTEN.

## 8. Open items

- OPEN: the box, levelFree n for every base n >= 1.
- OPEN: RS (section 5), the next test: the ray support law in the kernel, and the depth of the first-appearance
  primes.
- OPEN: whether "every twin base has an edge" gives levelFree n for some base (J4 (c)).
- OPEN, carried from session 132: A4 infinitude and the A3 (b) list, in the kernel.
- Closed here: A5 (i) backward (Hensel for prime powers) is `deep_root` with `deep_mul`. Every m prime to 6 that is
  deep at k divides T^k(X) - 1 for some X.

## 9. Files

- `C:/dev/primes/proofs/LineSK94Carry.lean`: 509 lines, 2 definitions, 39 theorems.
- `session133_axioms.txt`: 1222 lines, 0 errors, 0 sorryAx.
- `session133b.py` and `session133b_out.txt`: Table A (60 centers), Table B (three steps x 16 images), and the
  checks. Every factorization is complete.
