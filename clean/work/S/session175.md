# Session 175, line S: the goal tests of the class door, and the unstick protocol on C46's three ways

Child of S174 (`session174.md`: the cap law CAP, K114, and C46; left by the cap: the residue-avoiding run, the
class-controlled member, the primality of both members). Brief of 2027-01-01:
- run the goal tests of the class door first: (a) the towers, (b) the A_v window points, (c) any class-forcing
  construction on record with a class modulus above N_j at a column of level j; prove or refute record point 3;
- run the unstick protocol on the three ways C46 leaves;
- select one statement that names its rung and passes its goal test, or name the shadow the three ways share.

One session, one target. Computation, `session175a.py` with `session175a_out.txt`, is for the goal tests and the checks
only: levels 1 to 6, X <= 3000, gears below 2000, moduli Q <= 120. It runs no search, no enumeration of A_v points and no
full-period scan. Every member is factored completely up to 10^16; the 6 tower members above 10^16 were not factored
and are left out, with the count stated (Part A3). Labels: PROVED (kernel or written proof), WRITTEN, COMPUTED,
MEASURED, HEURISTIC.

## 0. Findings first

- **Record point 3, the class lemma, is PROVED (written, section 2.0).** For any Q >= 5: if every prime divisor of
  u - 1 and of u + 1 is +-1 mod Q, then Q | u.
  - At the level moduli Q = N_k = 2 * 3^(k+1) the kernel already decides it, and more strongly: given 3 | u, one deep
    member already forces 3^(k+1) | u [KERNEL `aligned_three`, `twin_level`, LineSK94Carry; C25].
  - The general-Q form is new. COMPUTED: 515 class-controlled cases at Q = 5..120, u < Q^2, with 0 exceptions (173 at
    Q = 5..60, the manager's count reproduced).
- **(a) The towers fail.** The size test of record point 2 is decided exactly by the kernel: T^j(X) + 1 < F_j^2 iff
  j = 1 and X = 3 or 6 [KERNEL `window_tower`, LineSK89Deep], i.e. the columns 18 (17, 19) and 198 (197, 199). The band
  form is K111 `band_tower`.
  - Beyond size (HEURISTIC, from the order law's root count): on one tower the class strike mass grows like k ln 3.
    The expected number of twin levels therefore converges, with a tail after k = 4 below 0.005.
  - At a fixed k over all X, the tower door is a twin statement for the polynomial pair T^k(X) -+ 1, which is stronger
    than deepLine.
- **(b) The A_v window points give no route, in either case.**
  - The volume estimate (WCV) decides the converging statement: its generic expectation converges. The column count
    decides windowFree's goal test: it passes, with 6, 8, 14, 26, 61, 127 window twins at v = 1..6, reproduced. But
    windowFree is the window route.
  - The two readings meet only through EW (=>), and the tension starts at v = 4, one level earlier than the record says:
    26 window twins against a generic E_4 = 1.22 window points, then 61 against 4 * 10^-56 at v = 5. At v <= 3 there is
    none (14 against E_3 = 4.65 * 10^5).
  - So either EW (=>) holds at every v >= 4, and the converging statement is windowFree restated; or EW (=>) fails at
    some v >= 4, and the A_v door is narrower than windowFree with a convergent generic expectation. EW (=>) stays
    OPEN.
- **(c) No class-forcing construction on record has a class modulus above N_j at a column of level j.**
  - By the class lemma Q | u, so v_3(Q) <= j + 1. A larger Q needs a factor prime to 3 that divides u, and its
    certificate is u + 1 < (Q - 1)^2, the window at modulus Q.
  - So the class door is one family of windows, running from windowFree (Q = N_j) to primality (Q = u).
- **Item 2: every idea of the protocol is a restatement or fails its goal test.** The idea that recurs in all three
  ways is to move the carry into the class coordinate.
- **Item 3: no statement is selected. The shadow the three ways share is the self-strike field of the level.**
  - Its rows are the level's own prime members p = N_j a + e (e = +-1), and its columns are the w.
  - Row p strikes at w = +-a mod p: first at its own column a and then at the mirror p - a (C39, C45).
  - After C46 and C47 these are the only gears none of the three ways controls without restating deepLine. On an
    aligned column they are the only possible strikers.
- **C47 (new, PROVED, written; K94 at the level moduli).** Class control at Q forces Q | u, and certifies by size
  only u + 1 < (Q - 1)^2.
- **Kernel.** No kernel file (no statement selected). The kernel last moved in session 174; session 175 is the first
  session since.

## 1. Record points (the manager's check of S174, applied)

Written into `session174.md` (section 8, record), `unstick_S.md` section 49 (record note), `STATE.md`, `TREE.md`, and the
session line of `line_S_construction.md`.

1. **The manager's independent check of session 174.** Checked:
   - session 174 committed and pushed (640a6e0);
   - the kernel:
     - `proofs/LineSK114Cap.lean` rebuilt alone on one thread: exit 0, empty log, olean written;
     - the manager's own audit: `cap_four`, `cap`, `cap_dvd`, `cap_le`, `cap_lift`, `cap_union` use propext,
       Classical.choice, Quot.sound; `nine_split` uses propext; no sorryAx;
     - the seven statements read against `session174.md`;
     - `proofs/LineSAxioms.lean` rebuilt: 1471 lines, 0 sorryAx, 0 errors, no difference from
       `session174_axioms.txt`;
   - the manager's own script:
     - CAP fails at 333 values of M in 25..360 and holds at the worst M for each floor(sqrt M) = 19..1000;
     - P(17) = 85085, P(19) = 1616615 >= 23^4 = 279841; the largest ratio of consecutive primes from 19 to 10^5 is
       1.2609;
     - the least uncontrolled gear: 7, 11, 17 at LIFT L = 2, 6, 30, and 7, 11, 13, 31 at HOME z = 5, 7, 11, 29;
     - 16 of the 23 gears in 5..97 forced (48-ii(i)), same list;
     - the carry mass 2.708 at q = 29, M = 10^12, against the Mertens form 2.823;
     - y = 243: 1457 = 31 * 47, 1459 prime, and 31 does not divide 9^4 - 1 = 6560.

   Not checked:
   - the class spread 49/162 (S174 2.1);
   - the band-range limit 0.811;
   - the 30 instances of 48-ii(ii);
   - the text of section 13 and the STATE.md edits.
2. **The tower size test (COMPUTED by the manager, read here in 2.1).**
   - For X in 3Z, T^k(X) is in 6Z and the column T^k(X)/6 has level v_3(X) + k - 1 >= k.
   - By K58 every prime divisor of T^k(X) -+ 1 is +-1 mod 2 * 3^(k+1). So class plus size certifies the column when
     |T^k(X)| + 1 < F_k^2.
   - That holds at k = 1 for X = 3 and 6 only, and at no X in 3..3000 for k = 2, 3, 4.
   - Reproduced (Part A1, A2): 800 cases, 0 exceptions to the level; the same two hits.
3. **The class lemma (WRITTEN by the manager; proved here in 2.0).** The twin columns of level >= v below F_v^2 are 6,
   8, 14, 26, 61, 127 at v = 1..6 (reproduced, Part B).
4. **Sessions since the kernel last moved:** 0 before this one (K114 in session 174). This is session 175. It writes no
   kernel file, so after it the count is 1.

Memory: every computation is bounded and chunked by part, and runs in under two minutes. Left out for size: the 6 tower
members above 10^16 in Part A3 (among them T^4(3) -+ 1); their class is the kernel law K58 and was not checked by
factoring.

## 2. The goal tests of the class door (item 1)

Notation: u = 6y; N_j = 6 * 3^j = 2 * 3^(j+1); F_j = N_j - 1; a column y has level v_3(y). "Class-controlled at Q":
every prime divisor of the member is +-1 mod Q. For Q = N_k this is "deep at k" [KERNEL `deep`, LineSK89Deep], and for
both members it is "aligned at k" [KERNEL `aligned_iff_deep`, LineSK94Carry].

### 2.0 Record point 3: the class lemma (PROVED, written)

**Statement (CL).** Let Q >= 5 and u >= 2. If every prime divisor of u - 1 and of u + 1 is +-1 mod Q, then Q | u.

**Proof.**
- A product of integers each +-1 mod Q is +-1 mod Q, and the empty product is 1. So u - 1 = e_1 and u + 1 = e_2 mod Q,
  with e_1, e_2 in {1, -1}.
- Then 2 = e_2 - e_1 mod Q:
  - (e_2, e_1) = (1, -1) gives u + 1 = 1, so Q | u;
  - (-1, 1) gives Q | 4;
  - (1, 1) and (-1, -1) give Q | 2.
- Q >= 5 leaves only the first case.

**Corollaries (WRITTEN).**
- CL1. A class-controlled member has every prime factor at least Q - 1. So if u + 1 < (Q - 1)^2, both members are prime
  (or u - 1 = 1). Class control certifies by size exactly the columns with Q | u and u + 1 < (Q - 1)^2. Writing
  u = Q w, these are w < Q - 2 + 1/Q: the window at modulus Q.
- CL2. At Q = N_k, Q | u says 3^k | y: class control at N_k forces level >= k. This is the kernel's `aligned_three`
  (K94), which needs only one member deep once 3 | u, and `twin_level` (K94): a twin center is aligned at k iff
  3^(k+1) | u (C25).
- CL3. Conversely every twin column is class-controlled at Q = u: its members u - 1 and u + 1 are -1 and +1 mod u.
  Class control at Q = u is primality. Between Q = N_j and Q = u lies the ladder of the divisors of u. The certificate
  at Q needs Q > sqrt(u + 1) + 1, the least such divisor.

**Whether K50-K114 decide it.** At the level moduli yes, with the stronger one-member form: `aligned_three`,
`twin_level`, and `deep_six` (K110, the class of a deep member mod N_v). At a general Q, no: the form with a modulus
other than 2 times a power of 3 is new.

**Check (COMPUTED, Part C).** At Q = 5..60 and 2 <= u < Q^2 there are 173 cases with both members class-controlled, with
0 exceptions to Q | u. At Q = 5..120 there are 515, again with 0 exceptions. Of these, 487 lie below (Q - 1)^2, and all
487 are prime pairs (0 exceptions to CL1).

Some moduli prime to 3 (Part C): 7 at 42 (41, 43); 17 at 102 (101, 103); 19 at 228 (227, 229); 23 at 138 (137, 139);
29 at 348 and 522.

### 2.1 (a) The towers

- **What the goal test decides.** Whether a tower value T^k(X), class-controlled at N_k by the order law, can certify
  a column by class and size at unboundedly many k. Record point 2 is the test.
- **The test.**
  - PROVED [KERNEL `window_tower`, LineSK89Deep]: for X in 3Z, X >= 3 and j >= 1, T^j(X) + 1 < F_j^2 iff j = 1 and
    X = 3 or X = 6. This is record point 2 exactly, as a kernel law, at every X and not only X <= 3000. The band form is
    [KERNEL `band_tower`, LineSK111TowerBand]: T^j(X) + 1 < F_j^3 iff (j = 1, X <= 15) or (j = 2, X = 3).
  - COMPUTED (Part A2): the hits at X <= 3000 are k = 1, X = 3, 6, giving the twin columns 18 (17, 19) and 198
    (197, 199). T^k(3) has 2, 4, 12 and 34 digits at k = 1..4, against F_k^2 = 289, 2809, 25921, 235225.
  - COMPUTED (Part A3): 240 members factored completely, with 455 prime divisors, 0 of them outside +-1 mod N_k (K58).
    6 members above 10^16 were left out. Example: T^2(3) -+ 1 = 5777 = 53 * 109 and 5779 (prime), with 53 = -1 and
    109 = 1 mod 54.
  - The modulus is N_k, and the column's level is v_3(X) + k - 1 (Part A1, 800 cases, 0 exceptions). So the tower's
    class is the level's own class only when v_3(X) = 1. With v_3(X) = L the class is N_k with k below the level
    (S168 OWN).
  - HEURISTIC, beyond size: the count on one tower.
    - COMPUTED (Part A4), the order law's root count: at every class prime p < 2000, T^k(X) = 1 mod p and
      T^k(X) = -1 mod p each have exactly 3^k roots X mod p. At every non-class prime they have none (k = 1..4,
      0 exceptions).
    - So a class prime strikes a tower member with weight 3^k/p. The class strike mass is
      3^k * sum 1/p over class primes up to sqrt M, which is ln(ln sqrt M / ln F_k) + O(1). This is checked at
      B = 10^4, 10^5, 10^6 for k = 1..4 (Part A5: 1.664 against 1.584 at k = 1, B = 10^6; 0.855 against 0.804 at k = 4).
    - On the tower of X = 3, ln M = 3^k ln((3 + sqrt 5)/2). So the mass is about k ln 3 - ln k + O(1), and the chance
      that both members are prime is about (ln F_k / ln sqrt M)^2, of order k^2 9^-k.
    - The partial sums settle by k = 6 (Part A5): the terms are 2.5 * 10^-2 at k = 4, 3.9 * 10^-3 at k = 5 and
      5.7 * 10^-4 at k = 6, with a tail after k = 4 below 0.005. One tower's expected number of twin levels converges.
    - Prior art, one line: this is the Fermat-number heuristic, with all prime factors forced into one class and
      summable expectations.
  - WRITTEN: at a fixed k, over all X in 3Z, the tower door asks for twins among the values of the polynomial pair
    T^k(X) -+ 1, of degree 3^k. That is a twin statement for polynomial values (Bateman-Horn type), which holds
    deepLine at level k as a special case. It is stronger than deepLine and gives no route to it.
- **Verdict: fails.** Class plus size certifies at k = 1 only. One tower's twin count converges. A fixed level over
  all X is a stronger form of the open statement.
- **Decided by:** K89 `window_tower` (the size test, exactly), K111 `band_tower` (the band), K58 `order_law_N`,
  `order_law_N'` (the class). K114 does not apply: the controlled set is a class, not the divisors of one integer.

### 2.2 (b) The A_v window points

- **What each reading decides.**
  - The volume estimate (S166, WCV, a PROVED inequality: Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5, tending to 0)
    decides the goal test of the converging statement, "A_v has a window point at unboundedly many v".
    - Through the lattice-point step (HEURISTIC; S166 WGT, E_v = 21.9, 1870, 4.65 * 10^5, 1.22 and 4 * 10^-56 at
      v = 1..5), a generic lattice with the covolume of O_v has a convergent expected number of window points over
      v >= 5.
    - So the converging statement needs a named structure of O_v. The known structured points are the cyclotomic ones,
      with members +-1 and +-3, which are not twin.
  - The column count (record point 3; COMPUTED, Part B) decides the goal test of windowFree (K87). The window twins of
    level >= v, y >= 1, number:

    | v | F_v | F_v^2 | columns of level >= v below F_v^2 | window twins | E_v (S166, generic window points of A_v) |
    |---|---|---|---|---|---|
    | 1 | 17 | 289 | 15 | 6 | 21.9 |
    | 2 | 53 | 2809 | 51 | 8 | 1870 |
    | 3 | 161 | 25921 | 159 | 14 | 4.65 * 10^5 |
    | 4 | 485 | 235225 | 483 | 26 | 1.22 |
    | 5 | 1457 | 2122849 | 1455 | 61 | 4 * 10^-56 |
    | 6 | 4373 | 19123129 | 4371 | 127 | below 4 * 10^-56 |

    The count grows, so windowFree passes its goal test as a count. It is the window route (C17, C18, C20). The
    columns at v <= 3 are listed in `session175a_out.txt`; the record's 6, 14 and 61 at v = 1, 3, 5 are reproduced.
- **Whether they disagree.**
  - As stated they do not: they count different objects. The volume counts lattice points Z of O_v in W_v; the column
    count counts integers y.
  - They meet only through EW (=>), the statement that every window twin of level >= v is a point of A_v.
  - If EW (=>) held at v, A_v would hold at least as many window points as there are window twins. So the window twin
    count is a lower bound that EW (=>) would force on the window points.
    - At v <= 3 the generic count is far above it (14 against 4.65 * 10^5 at v = 3), with no tension, and EW (=>) at
      v = 3 is PROVED for all 14 by instance (S157-S160).
    - At v = 4 it is 26 against 1.22, at v = 5 it is 61 against 4 * 10^-56, and at v = 6 it is 127 against less.
  - So the tension begins at v = 4, where the generic count first falls below the window twin count. The record put the
    goal test from v = 5; the level-4 line is new here.
- **What the disagreement says about EW (=>) at v >= 4 (HEURISTIC, no instance).**
  - Generically, EW (=>) is expected to fail at v = 4 for all but about one of the 26 window twins, and at v = 5 for
    all 61. The record is consistent with this: LSF6 found short forms for none of the 26 (S158), and the descent for
    1620 stops at a floor (LDS4, S160).
  - Then there are two cases:
    - EW (=>) holds at every v >= 4. Then O_v carries a structure that places a growing number of non-generic points,
      and the converging statement is windowFree restated (S161: the two are one statement where EW holds both ways).
    - EW (=>) fails at some v >= 4. Then the A_v door is strictly narrower than windowFree, and its generic expectation
      converges. It fails its goal test.
  - Either way the A_v door gives no route that windowFree does not. EW (=>) at v = 4 is the level that separates the
    two cases. It stays OPEN; no enumeration of A_v points is run here.
- **Whether K50-K114 decide it.**
  - EW (<=) is K109 `deep_window_twin`.
  - The windowFree forms are K87 and K89 `window_deep`.
  - Neither EW (=>) nor the converging statement is decided by a kernel law. WCV is a written inequality.
- **Verdict: fails as a route.** The A_v door is windowFree restated or has a convergent generic expectation.
  windowFree itself stays untouched and is not aimed at here.

### 2.3 (c) A class-forcing construction with Q above N_j at a column of level j

- **What the goal test decides.** Whether a construction forces every prime divisor of both members into a class
  modulo a Q larger than the level's own modulus. Its certificate would then reach members above F_j^2.
- **The test (PROVED by CL, section 2.0).** Such a column has Q | u.
  - Since v_3(u) = j + 1 at level j, v_3(Q) <= j + 1. No construction can force a 3-power class finer than its column's
    level.
  - A Q > N_j therefore has a factor r prime to 3 with r | u (a prime r >= 5, or a power of 2 above 2), and then
    y = 0 mod r as well.
  - Its certificate by size is u + 1 < (Q - 1)^2 (CL1): the window at modulus Q, with u = Q w and w < Q - 1. At Q = u
    the window is the whole column, and class control is primality (CL3).
- **On the record.** None. Every class-forcing construction on record forces the modulus N_k at a column of level
  at least k:
  - the towers (K58 order law, K85 `leg_class` mod 3^(k+1); level v_3(X) + k - 1 >= k);
  - the twisted tower S^v (S151, S156 LTW);
  - the points of A_v (norms from K_v, with their class mod N_v through EW (<=), K109);
  - the double tooth (K108 `tooth_glue_iff`, level v);
  - the tooth gears aN + e (K112, C39).
  - C37 (DGB) adds: any polynomial producer of depth at v has every irreducible factor of degree divisible by 3^v.
  - A construction with r >= 5 in its modulus would be a degree-r analogue of the tower (the Dickson polynomial of
    degree r, with its order law in r-powers; prior art, Lucas sequences). It is not on record, and its values face
    the same size test as K89 at its own window.
- **Verdict: none on record.** By CL a larger modulus buys the window at that modulus and nothing beyond it. The
  class door is the family of windows {Q | u, u + 1 < (Q - 1)^2}, from windowFree (Q = N_j) to primality (Q = u).
- **Whether K50-K114 decide it.** The 3-power part is decided by K94 `aligned_three` (C25). The part prime to 3 is
  decided by CL (written), not by the kernel.

## 3. The unstick protocol on C46's three ways (item 2)

In each way: the object, the attack vectors on record, the reason for failure with what it left untouched, the shadow,
the ideas with their realisations, and the constraints beside each idea. An idea that is the run bound, windowFree or
deepLine restated is marked and not selected.

### 3.1 The residue-avoiding run

**The object.** A column of level j at the origin whose two residues -+1 (times N_j^-1) mod every gear p <= q are
avoided. Below the square of the next gear it is a twin column (`twin_iff_gears`, C44).

**Attack vectors on record.**
- windowFree (K87), with its exact forms `window_deep` and `open_deep` (K89) and certFree and baseFree (K90). The
  window certificate is exact; its existence at unboundedly many levels is OPEN (S141-S161).
- The runs from the origin (S173): levels 1..6, 89 columns, 83 struck; w_1..w_11 = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105,
  35. R_j(q) is first certified at q = 5, 11, 29 (j = 1, 2, 3) and at no q <= 97 for j = 4..6.
- RFW (S172), ORB and ORL (S173): the run bound in three forms, pre-registered and not aimed at.
- The ray (S172, C44): FOLD, ORUN, the open column in (q, q^2]: deepLine restated.
- Line S at level 0 (S47-S57): FW(q), the longest struck run of the rows 5..q below W(q), with its count form. The same
  run bound.
- The carry mass at a free range (S174 48-i(ii)): 0.664 to 1.531 at q = 29 on levels 1..6, growing like
  2 ln(ln sqrt M / ln q).

**The reason for failure.**
- The run certifies a column only while every gear up to the member's square root lies in its range. So existence at
  growing scales is a run bound (FW, RFW).
- Letting the member rise above q^2 leaves a carry whose mass diverges.
- Untouched: the closers of the run are located progressions, the Bezout offsets (1 + m p)/N_j. The record reads the
  closing set by size only (S174 2.1).

**The shadow.** The carry (S173): the gears in (q, sqrt M].

**Ideas.**
- **1-i. Move the carry into the class coordinate (composition with the class door).**
  - The idea: ask the run to avoid only the gears outside +-1 mod N_j, up to sqrt M. A column that does so is aligned
    at j (K94), and its remaining carry is the level's class gears in (F_j, sqrt M].
  - Realisation (a), WRITTEN: the class carry mass on an aligned column is
    2 sum 1/p over p = +-1 mod N_j in (F_j, sqrt M], about (2/3^j) ln(ln sqrt M / ln F_j). At M <= F_j^c it tends to 0
    along the levels. The band case is TSC (C41). What counts: the twin share of the aligned columns stays away from 0.
  - Realisation (b), MEASURED on record: the tooth share of the own-level aligned band columns is about 1.3 * 3^-L
    (TSH, C41), so the class carry is light.
  - Constraints: C25, C35, C39, C40, C41, C46 (the aligned set is not a divisor set, so CAP does not apply), C47.
  - Mark: **deepLine restated.** The hard part moves to the existence of an aligned column, which is a residue-avoiding
    run over the non-class gears up to sqrt M (two residues each). The carry becomes light and the run becomes the whole
    of the statement.
- **1-ii. The inverse object: the struck set as a mirror-symmetric covering.**
  - The idea: the struck set of level j is the union over p of the two walks +-a_p + pZ, a_p = N_j^-1 mod p. It is
    symmetric about the origin (C45). An open column is a point the covering misses.
  - Realisation (a): the least uncovered w of the symmetric system, the level's Jacobsthal-type function.
  - Realisation (b): the covering read on the fields construction (rows = gears, columns = w, strikes at +-a_p from the
    origin).
  - Constraints: C23 (no finite list blocks the line), C26, C44, C45.
  - Mark: **the run bound restated** (RFW, FW).
- **1-iii. Transport the run by CL to other moduli.**
  - The idea: a run at modulus Q with Q | u, certifying below (Q - 1)^2, with Q chosen from the divisors of the column
    (CL3).
  - Realisation (a): the window at Q = N_j d for d | w.
  - Realisation (b): the least divisor of u above sqrt(u + 1) + 1, read as the column's own certificate modulus.
  - Constraints: C17, C18, C20, C47.
  - Mark: **windowFree restated** at Q = N_j and primality at Q = u. Nothing between has a producer.

### 3.2 The class-controlled member

**The object.** A column whose members have every prime divisor in +-1 mod Q. By CL, Q | u, and the column is
certified by size below (Q - 1)^2, or in the band off the teeth (K110).

**Attack vectors on record.**
- The towers, through the K58 order law: K89 `window_tower` (the window only at 18 and 198); K111 `band_tower` (the
  band only to level 2); CHB (rho_d tends to infinity); OWN (own level v_3(X) + d - 1); and section 2.1 here (the count
  on one tower converges).
- The twisted tower S^v (S151, LTW in S156) and K111 `band_twist`.
- The points of A_v:
  - lines (LA1; LR FALSE AS STATED at v = 2) and conics (CE1; CW2, CPR FALSE AS STATED);
  - the relative norm and lifts (RN, UCN, LEQ, LUP_3 OPEN);
  - short forms (LSF6 FALSE AS STATED at v = 4), steering (LST FALSE AS STATED), descent (LDS4 FALSE AS STATED);
  - fibres, chords and planes (S163-S165);
  - the goal test WCV and WGT (S166), and section 2.2 here (the tension begins at v = 4).
- The band and the teeth: K110 `band_cert` and the tooth laws; bandOpen, MEASURED with 32, 180, 1029, 5934, 38967
  columns at v = 1..5; ZAL, held at v = 1..5; DT2 FALSE AS STATED.
- OLE, OLD, DTA, MIR (S168-S169), and DGB (C37): a polynomial producer of depth at v has degree divisible by 3^v.
- CLS and TSC (S170, C40, C41): depth and every producer are blind, and the tooth side converges.
- K85 `leg_class`, and the class spread of S174 2.1, measured.
- CL (this session, C47).

**The reason for failure.**
- Class control certifies by size only at Q | u, u + 1 < (Q - 1)^2: the window at modulus Q (CL1). Beyond the square
  only the band certifies (to F^3, with the two-prime teeth located).
- The producers leave the window at level 2 and the band at level 3, and the count on one tower converges. The window
  points of A_v have a generic expectation below the window twin count from v = 4.
- Untouched:
  - the aligned columns that are no producer's value (the aligned set L_v cap (-L_v), MIR);
  - the composites of class-controlled members above F^3, with three or more class primes, which no law on record
    locates.

**The shadow.** The class gears of the level above its floor, p = N_j a + e in (F_j, sqrt M]. On an aligned column
they are the only gears that can strike (K89 `deep_floor`, K110). By C39 and C45 each strikes at its own column a and
at the mirror p - a, then with period p.

**Ideas.**
- **2-i. The tooth complex: the class composites located at every order (composition of the band law with higher
  orders).**
  - The idea: an all-deep number below F_v^(r+1) is a product of at most r class primes (each at least F_v,
    K89 `deep_floor`). Its column sits at a polynomial offset from the origin: for three primes
    (aN + e_1)(bN + e_2)(cN + e_3) = N w + s, with w = N^2 abc + N(ab e_3 + ac e_2 + bc e_1) + (a e_2 e_3 + b e_1 e_3
    + c e_1 e_2).
  - Realisation (a): write and prove the three-prime law, the analogue of `deep_two` (K110): an all-deep number below
    F_v^4 is a prime, a two-prime tooth or a three-prime tooth. What counts: the iff in the kernel.
  - Realisation (b): the order-r tooth mass on own-level aligned columns in (F^r, F^(r+1)), the analogue of TSC. What
    counts: it is summable over levels at every fixed r.
  - Constraints: C35, C36 (producers leave the band), C37, C39, C40, C41, C47.
  - Goal test (WRITTEN): an open aligned column off every tooth of order <= r in (F_v^r, F_v^(r+1)) at unboundedly
    many v gives deepLine (rung: deepLine, as `band_line` does for r = 2). The count grows, so it passes as a count.
    But its content is a twin column of level >= v in a fixed power range of F_v.
  - Mark: **deepLine restated** (bandOpen at order r). The tooth law itself is structure on the part alone; it is
    listed in 6.2.
- **2-ii. A different modulus: class control at Q = N_j r, r >= 5 prime, r | y.**
  - The idea: a degree-r tower (the Dickson polynomial of degree r) forces classes mod powers of r by its order law.
    Composed with the level, it would force the class mod N_j r.
  - Realisation (a): write the order law for the degree-r tower (prior art: Lucas sequences).
  - Realisation (b): the size test at its own window, as in K89. A value of degree r^k at X >= 2 is at least about
    2^(r^k), against (Q - 1)^2 of order r^(2k) times 9^j. So it fails from k = 2 at every r >= 5 (WRITTEN, the same
    estimate as `window_tower`).
  - Constraints: C20, C36, C37, C47.
  - Verdict: **fails its goal test by size.** A larger modulus buys only the window at that modulus (CL1).
- **2-iii. The inverse: the non-aligned columns, read by the class index.**
  - The idea: in (Z/N_j)*/{+-1}, cyclic of order 3^j, the indices of the prime factors of a level-j member sum to 0,
    because the member is -+1 mod N_j. A non-class factor therefore needs another non-class factor of opposite index.
  - Realisation (a), WRITTEN: the zero-sum law of the factor indices.
  - Realisation (b), on record: the 8 run teeth of S173 and S174 have index pairs (c, -c), such as 31 * 47 = 1457.
  - Constraints: C18 (the class pair {e, -e}), C39, C47.
  - Verdict: **fails.** Every composite member is a zero-sum factorization, which is a tautology of the level. Which
    pairs land at a column is the Bezout form (S174 2.1).
- **2-iv. A different quantifier: class control at every Q | u at once (the ladder of CL3).**
  - Realisation (a): the certificate at Q covers u + 1 < (Q - 1)^2, so the column is certified at the least divisor of
    u above sqrt(u + 1) + 1.
  - Realisation (b): the window at Q = N_j d with d | w. A column w = d e, e < N_j d, is certified if both members are
    class-controlled at N_j d.
  - Constraints: C17, C20, C47.
  - Mark: **windowFree restated** at Q = N_j and primality at Q = u.

### 3.3 The primality of both members

**The object.** deepLine (K113): for every j, a twin column of level >= j.

**Attack vectors on record.**
- The chain: levelFree (S141), keepFree, deepFree (S144), highSink (K105 `deep_high`), twinUnb (K97 `high_twin`), and
  `level_deep` (K105).
- `deep_iff`, reachHalf and `band_line` (K113, C42): every rung's twin content is deepLine.
- The ray (C44) and the origin object (C45): FOLD, ORUN, LIFT, HOME, COL, ORB, ORL.
- CAP (C46) and CL (C47).
- The counts of deepLine (S172): 0.96 to 1.00 of the pair estimate at j = 0..6, up to 10^7.
- The side tree (S171, C43), and the certificates of lines Y and U (CK, the fixed witness).

**The reason for failure.** Primality is certified on record only through the other two ways (exclusion by position
below q, or by class below Q - 1 and with the located teeth to F^3), or it is assumed. Every rung restates it.
Untouched: a certificate that excludes a gear in (control scale, sqrt M] by some means other than divisibility of one
integer (C46), a fixed residue set or a class.

**The shadow.** The certificate itself. Every certificate on record excludes prime factors below sqrt(member), and
control reaches only up to a scale the construction fixes.

**Ideas.**
- **3-i. The owner's alignment: a mirror walk of the left leg meets a mirror walk of the right leg.**
  - On record: y's double tooth carries a level-v tower point iff 1 + 6y divides a level-v right leg and 1 - 6y a level-v
    left leg (K108 `tooth_glue_iff`); one base carries both members of every all-deep column (DTA, C38). The alignment
    exists, forced, at every aligned column and at every level up to v_3(y) - 1 of a twin center (`twin_level`, C25).
  - Realisation (a): read primality as the alignment at the top level. A column aligned at k with member below F_k^2
    is twin (K94 `aligned_twin`).
  - Realisation (b): read where the alignment's base sits (S162 LINK, the window base orbit; DTO FALSE AS STATED,
    S149).
  - Constraints: C19, C25, C38, C47.
  - Verdict: **the alignment certifies the class.** It certifies primality only through size at the column's level:
    windowFree restated. Above the window the only law on record is the band's teeth (2-i). For the owner's point to
    hold, an alignment law would have to exclude the class gears in (F_k, sqrt M]. That is the shadow named in 3.4.
- **3-ii. The dual of the certificate: the composites located at their factors' walks.**
  - The idea: p divides N_j w + s iff w = -s N_j^-1 mod p, so every composite member is located at its factor's walk.
    Primality means being off every walk up to sqrt M.
  - Realisation (a): the fields construction at a level (rows = gears, columns = w, strikes at the two walks).
  - Realisation (b): split the rows into class rows and non-class rows. On an aligned column only the class rows act
    (2-i, 3.4).
  - Constraints: C23, C39, C44, C45.
  - Mark: **the sieve restated.** Its class part is 2-i.

### 3.4 The three read together

- **The idea that recurs.** Move the carry into the class coordinate: 1-i, 2-i, 3-i(a), 3-ii(b). In each way, pushed,
  the gears between the control scale and sqrt(member) are asked for.
  - The run pays for all of them.
  - The class door pays for every gear outside the class, and leaves the class gears above F_j.
  - Primality pays for all of them at once.
- **What the three share.**
  - CAP (C46) closes the divisor-set control, and CL (C47) puts the class control at Q | u with the window at Q.
  - After both, the only gears that none of the three controls without restating deepLine are the level's own class
    gears in (F_j, sqrt M]: the primes p = N_j a + e, e = +-1.
  - Such a prime is the member of its own column a, one of the level's own prime members. By C39 and C45 it strikes
    the level at w = +-a mod p: first at a (itself), then at the mirror p - a (where it divides the other member,
    (N_j - 1) p), and then with period p.
- **The shadow: the self-strike field of level j.**
  - Its rows are the level's own prime members p = N_j a + e, and its columns are w >= 1. Row p strikes at
    +-a + pZ.
  - It is a field in the owner's sense: gears by columns, with strikes at the offsets +-a from the origin 0, and each
    row mirror-symmetric about 0 and about every multiple of p/2.
  - On an aligned column of level j every striker below sqrt M is a row of this field [K89 `deep_floor`; K110;
    C39]. An aligned column is twin iff no row p <= sqrt(N_j w + 1) strikes it. The band law (K110) is the field's
    two-row part below F^3.
- **The object it outlines.** The level acting on itself. The residue-avoiding run leaves all gears above q, the class
  door leaves the rows of this field above F_j, and primality leaves all of them. In every case the part that is left
  without restating contains the rows of this field.

Constraints beside the reading: C17 to C20, C25, C35 to C41, C44, C45, C46, C47.

**Never run, updated:**
- Struck: 49's open object (the class-controlled member read against C46: sections 2.0 to 2.3).
- Still never run: as after 49. Of this section's ideas: 2-i (a) and (b), the tooth complex of order 3; 2-ii (a); and
  the self-strike field built in its own coordinate.

## 4. The selection (item 3)

- **No statement passes with a rung.**
  - 1-i, 1-iii, 2-i, 2-iv and 3-ii are restatements of deepLine, windowFree or the run bound.
  - 2-ii and 2-iii fail their goal tests.
  - 3-i certifies the class; it reaches primality only through the window.
- **The candidate closest to passing is 2-i**, the tooth complex. Its open form at unboundedly many levels names the
  rung deepLine (through the analogue of `band_line`), and it passes as a count. But its content is a twin column of
  level >= v in a fixed power range, which is bandOpen at order r: deepLine restated. By the rule it is not selected.
- **The shared shadow, named:** the self-strike field of the level (3.4). Its rows are the level's own prime members
  p = N_j a + e, striking at +-a mod p, first at their own column and then at the mirror.
- **The object it outlines:** the level striking itself. An aligned column is twin exactly when it escapes the rows of
  this field below its square root, and every construction on record controls those rows by size only.
- Nothing is pre-registered, and nothing is built beyond naming the object.

## 5. Counterpoint and adjudication

- **CL (record point 3), proved.**
  - Counterpoint: the lemma is a two-line congruence argument.
  - Adjudication: as mathematics it is elementary. Its role is the cap on the class door. Together with CAP it closes
    every construction that controls the gears by a class and certifies by size, at every modulus, in one law. It also
    shows that the ladder of moduli runs from the window (Q = N_j) to primality (Q = u). The result stands, as C47.
- **(a) The towers fail.**
  - Counterpoint: the size test reads exact tower values; the record's constructions take tower values only modulo
    M^2 - 1 (C19, C20), so size is the wrong constraint for the tower.
  - Adjudication: C20 already says that a law for the window from scale 2 on must use centers that are tower values
    only modulo M^2 - 1. That is the congruence form of C19, which is the whole of deepLine (one congruence per twin
    center). The goal test here is for the tower as a producer, and there it fails by the kernel law and by the
    convergent count. The verdict stands.
- **(a), the count.**
  - Counterpoint: the heuristic treats the tower's members as random among class-controlled numbers, while the tower is
    a structured sequence.
  - Adjudication: the root count 3^k/p is exact (Part A4, and K58 for the class). The heuristic uses only that the class
    primes strike with their exact root density, and it is labelled HEURISTIC. The verdict rests on the kernel size
    law; the count is a check.
- **(b) The A_v door fails.**
  - Counterpoint: O_v is a structured lattice. EW (=>) holds at v = 3 for all 14 window twins, so structure may carry
    it further.
  - Adjudication: at v = 3 the generic count (4.65 * 10^5) is far above 14, so v = 3 sits inside the generic
    expectation. If the structure exists at v >= 4, the converging statement is windowFree restated (S161). In either
    case the door gives no route. EW (=>) at v = 4 stays OPEN, as the level that separates the two cases. The verdict
    stands.
- **(c) None on record.**
  - Counterpoint: a Dickson-r tower composed with the 3-tower could force a class mod N_j r at level j, and its window
    is larger.
  - Adjudication: its window is the window at Q (CL1), and its values face the size test of its degree. The idea is
    2-ii, and it fails by size. The verdict stands.
- **The selection: none.**
  - Counterpoint: 2-i's tooth law is structural (teeth, offsets from an origin), as the owner asks, and it passes as a
    count.
  - Adjudication: the tooth law is structure on the part alone, and it is kept as open in 6.2. The statement that
    would carry a rung is bandOpen at order r, which is deepLine in a fixed power range. The rule excludes it.
- **The shadow.**
  - Counterpoint: the self-strike field is the sieve by the class primes, restated.
  - Adjudication: as a set of strikes, yes: the strikes are those of C39. What is new is the reading. After C46 and C47
    it is the one part that all three ways leave, and on aligned columns it is the whole striking set. It is named as the
    shadow.

## 6. Constraints and open items

### 6.1 The constraint added (C47, PROVED, written; K94 at the level moduli; in `line_S_construction.md` section 14)

C47. For Q >= 5: if every prime divisor of u - 1 and of u + 1 is +-1 mod Q, then Q | u (CL). At Q = N_k this is K94
`aligned_three` (one deep member with 3 | u suffices) and `twin_level`. Class control certifies by size exactly the
columns with Q | u and u + 1 < (Q - 1)^2, which is the window at modulus Q. At Q = u it is primality. No construction
forces a 3-power class finer than its column's level, and a modulus prime to 3 must divide the column. A statement
through the class door must say which modulus it uses and how it excludes the class gears above Q - 1. Below (Q - 1)^2
it is the window, and in (F^2, F^3) it is the band (K110).

The next statement must respect C1 to C47, with C19, C20, C25, C35 to C41, C44, C45, C46 and C47 most in play.

### 6.2 Open items

- **Closed here:**
  - the record points (the S174 check; the tower size test; the class lemma; the session count);
  - CL, PROVED (written; C47);
  - the goal tests of the class door: (a) the towers fail, (b) the A_v door fails as a route, (c) none on record;
  - the protocol on the three ways, with no statement selected and the shared shadow named.
- **Measurement with no structural content:**
  - the class strike masses and the one-tower expectations (Part A5);
  - the window twin counts 6, 8, 14, 26, 61, 127 (Part B);
  - the 515 CL cases (Part C).
- **The open statement restated:**
  - windowFree and its family of windows at Q | u (1-iii, 2-iv);
  - the converging statement, if EW (=>) holds at every v >= 4;
  - bandOpen at order r (2-i's open form);
  - the aligned column escaping the self-strike field (3.4);
  - the run over the non-class gears (1-i);
  - the twin values of T^k(X) -+ 1 at a fixed k (2.1);
  - from S172 to S174: FOLD, ORUN, the ray's open column, the positive twin share among q-open columns.
- **Open on the part alone:**
  - RFW and ORB (OPEN, the run-bound route, not aimed at); ZLO(6) (pre-registered, OPEN, an instance); ORL (OPEN,
    excluded by the window rule).
  - EW (=>) at v = 4 (OPEN): the level that separates the two cases of 2.2. An attack is the 26 window twins of level
    >= 4 against A_4, one at a time. It is an enumeration of A_v points and is not run here.
  - The tooth complex of order 3 (OPEN, on the class part alone). Exact statement: an all-deep number of level v below
    F_v^4 is a prime, a two-prime tooth or a three-prime tooth, the three-prime tooth at
    w = N^2 abc + N(ab e_3 + ac e_2 + bc e_1) + (a e_2 e_3 + b e_1 e_3 + c e_1 e_2). An attack is the analogue of
    `deep_two` (K110) in the kernel, then the order-3 tooth mass against TSC. It proves no rung.
  - The self-strike field of a level, built in its own coordinate (rows p = N_j a + e, strikes +-a + pZ): the object
    the shadow outlines. An attack is to build it at level 1 (N = 18) as a field, with the aligned columns as its
    support, and read the rows' mirrors. No statement on it is pre-registered.

## 7. Files

- `session175.md` (this file); `session175a.py` with `session175a_out.txt`.
- No kernel file (no statement selected); `proofs/` is unchanged.
- `session174.md` (section 8, record); `unstick_S.md` (section 49 record note; section 50); `line_S_construction.md`
  (session line; C47); `STATE.md`; `TREE.md`.
- No build log in work/S.
