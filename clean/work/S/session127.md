# Session 127, line S: the unstick round on the regime, and the first test of the ray

Parent: session 126 (the window form and the pairing as maps, K87; stop object: the complement of the cells'
progressions). The brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 0. Points for the record from the session-126 check

- **The ray test of session126.md section 4.**
  - Its second statement ("the first striking gear at each closed ray point has ord+-(3 mod p) <= 2j") is FALSE AS
    STATED. For w = 1..15 and scales 1..40 there are 575 closed points, and 53 fail. The first is w = 1, j = 5:
    1457 = 31 * 47 and 1459, gear 31, ord+-(3 mod 31) = 15 > 10.
  - Its first statement is `tooth_return` read along the ray, so the kernel decides it. The test is not run further.
  - Prior art: the ray of w is the sequence 6w * 3^j -+ 1, and covering sets for such sequences (Sierpinski,
    Riesel) are the known object.
  - Counterpoint: the bound 2j was a guess at how fast a ray's striking gears grow, not a law.
  - Adjudication: the refutation removes the size guess and leaves the scale classes of a gear on a ray. Those are
    exact, and they are the object of part 3.
- **L87 and C18.** Four statements are written or measured, not kernel:
  - "each nontrivial class pair holds exactly one cell" (written);
  - "(3^j - 1)/2 cells" (measured j <= 3, with written count);
  - "every strike reduces to a cell strike" (written; `strike_p3` is the identity, the bound on the reduced cofactor
    is written);
  - "the class group is cyclic" (measured j <= 3; prior art Gauss).
  session126.md L87.3 and L87.4 and C18 are marked so.
- **Prior art for the window form.** The one-member version of windowFree asks for primes 2w * 3^(j+1) -+ 1 with
  w < 2 * 3^(j+1) at unboundedly many j. Its base-2 analogue, the infinitude of Proth primes, is listed as open.
- **The state.** The box has five forms: mirrorPrime, levelFree n, baseFree, certFree n, windowFree. The kernel holds
  the implications among them. No session proved that an open column, a prime slot or a regime row exists.
- **After the old gears.** A surviving member is one prime or two (`three_free`, `small_factor`). The old gears do not
  separate the two cases. The joining gears do, and so does one leg divisibility (`leg_class`).

## 1. The round

Written as Part 2 of `unstick_S.md` (sections 4 to 6): C15, C16, C17, C18 and the stop objects of sessions 124, 125
and 126, each with its object, approaches, reason, shadow, and ideas with realisations and existence lines. S1 is
decided in section 5 there (PROVED, `aligned_iff`). The reading together (section 6) selects the ray.

## 2. Pre-registration of the first test of the ray (written before the kernel file and before any computation)

### 2.1 Theory

The ray of w is the column w followed across the scales: members 6 * 3^j * w -+ 1.

- **The strike law.** Gear p strikes the ray at scale j exactly when 3^j = (6w)^(-1) (left) or 3^j = -(6w)^(-1)
  (right) mod p. So its strikes form at most two classes of j mod ord(3 mod p):
  - none if neither +-(6w)^(-1) lies in <3>;
  - one if exactly one does;
  - two, half a period apart, if -1 lies in <3>.
  This is K86 `tooth_return` read along the ray.
- **A covering set** is a finite set S of gears whose classes cover all of Z/L, with L = lcm of their orders. A ray in
  the right class mod prod(S) is struck at every scale. Once its members exceed max(S), the ray is closed at every
  scale by construction.
- **The candidate.** S = {5, 7, 13, 73}, with ord(3) = 4, 6, 3, 12, so L = 12 and 3^12 - 1 = 2^4 * 5 * 7 * 13 * 73.
  - Gear 7 has -1 = 3^3, so its two classes e, e + 3 mod 6 cover one whole class mod 3.
  - Gear 13 (odd order) covers one class mod 3.
  - In the remaining class mod 3, gear 5 (classes a, a + 2 mod 4) covers two of the four residues mod 12. The other
    two differ by 6 mod 12, and gear 73 (classes b, b + 6 mod 12) covers them.
  - CRT on w mod 5 * 7 * 13 * 73 = 33215 places the classes.
- **What a covering does and does not do.** A covering blocks a ray, so it supplies non-existence. The owner's "cannot
  be blocked by construction" is then the complement: the rays that no finite gear set covers.

### 2.2 Statements, with the kernel status first

- **R1.** For w in one class mod 33215, every scale j has a member of the ray divisible by 5, 7, 13 or 73.
  - Kernel status: not decided (`tooth_return` gives the periodicity; no covering statement exists).
  - Prediction: such classes exist, and the statement is PROVED in the kernel (`ray_cover`).
  - Refutation: no class of w mod 33215 covers all twelve residues of j.
- **R2** (can fail).
  - The rays w = 1 (from scale 2), 3 and 7 are closed at every scale to 40 (peer scan).
  - Prediction: each of them is covered by a finite gear set, with L <= 360 and gears below 10^6.
  - Refutation: one of the three has no covering with L <= 360.
- **R3** (check).
  - The rays w = 2, 4, 5 and 10, open at scales 14, 9, 21 and 18, have no covering with L <= 360 whose gears lie
    below their members at those scales.
  - This is forced if R2's computation is right.
- **R4** (check). Gear p strikes the ray of w at some scale iff +-(6w)^(-1) lies in <3> mod p. Checked for w <= 15
  and every gear below 1000 against direct division at scales 0..ord - 1.
- **S1** (round, section 5).
  - Kernel status: K85 `regime_twin_iff` gives the two members on legs of possibly different bases. One congruence
    at one X is not in K50-K87.
  - Prediction: PROVED (`aligned_iff`).

### 2.3 Scorecard

| # | Statement | Prediction | Result |
|---|---|---|---|
| S1 | twin iff one congruence (M^2 - 1) \| T^k(X) - M in the regime | PROVED | PROVED, `aligned_iff` |
| R1 | covering set {5, 7, 13, 73}, period 12 | classes exist; PROVED | held: 192 classes mod 33215, least 401; PROVED, `ray_cover` |
| R2 | rays 1, 3, 7 covered with L <= 360 | yes for all three | FALSE AS STATED: none of the three is covered (caps L <= 360, gears < 10^6) |
| R3 | rays 2, 4, 5, 10 not covered | forced | held: no ray w <= 15 is covered at the caps |
| R4 | blind-gear law | 0 exceptions | held, 0 exceptions |

## 3. Results

### 3.1 The kernel file, LineSK88Ray (2 theorems, 119 lines)

It imports LineSK87Cells. The audit through K88 has 1110 lines, 0 errors and 0 sorryAx. Both theorems use the three
standard axioms.

- **`aligned_iff` (S1).** Let w >= 1 and M = 6 * 3^k * w with M + 1 < F_k^2. Then
  (exists X, (M^2 - 1) | T^k(X) - M) iff (M - 1 and M + 1 are both prime).
  - Forward: M - 1 | T^k(X) - 1 and M + 1 | T^k(X) + 1. The base 6n with 6n = X mod each member exists because
    M -+ 1 is coprime to 6. Then `tc_iter_dvd_sub` and `regime_prime` apply.
  - Back: `deep_member` places each member on a leg; `tc_iter_neg` fixes the sign; `crt_free` joins the two.
- **`ray_cover`.** If w = 401 mod 33215, then at every scale j one of 5, 7, 13, 73 divides (6 * 3^j * w)^2 - 1, that
  is, a member of the ray. The proof uses 3^12 = 1 mod 33215, so j is read mod 12, with one case per residue.
- **Earlier analogue.** K35 `MirrorLegs.aligned_iff_twin` is the same shape for the gear machine q ("aligned" =
  missed by the gears up to q). S1 is its tower form: the congruence (M^2 - 1) | T^k(X) - M replaces the gear-free
  condition.

### 3.2 The ray computations (session127b.py, session127b_out.txt)

**R1.** 192 of the 33215 classes of w are covered by {5, 7, 13, 73}; the least is w = 401. The ray of 401 at scales
0..11:

| j | members | struck by |
|---|---|---|
| 0 | 2405, 2407 | 5 L, 13 L |
| 1 | 7217, 7219 | 7 L |
| 2 | 21653, 21655 | 5 R |
| 3 | 64961, 64963 | 13 L |
| 4 | 194885, 194887 | 5 L, 7 R |
| 5 | 584657, 584659 | 73 L |
| 6 | 1753973, 1753975 | 5 R, 13 L |
| 7 | 5261921, 5261923 | 7 L |
| 8 | 15785765, 15785767 | 5 L |
| 9 | 47357297, 47357299 | 13 L |
| 10 | 142071893, 142071895 | 5 R, 7 R |
| 11 | 426215681, 426215683 | 73 R |

**R2 and R3.** No ray w = 1..15 is covered at any period L <= 360 by the gears p < 10^6 with ord(3 mod p) | L. Cap:
prime factors of 3^L - 1 at or above 10^6 are not included. Best coverage found:

| w | best | w | best | w | best |
|---|---|---|---|---|---|
| 1 | 198/240 | 6 | 272/300 | 11 | 98/108 |
| 2 | 272/300 | 7 | 226/240 | 12 | 216/240 |
| 3 | 198/240 | 8 | 272/300 | 13 | 140/180 |
| 4 | 216/240 | 9 | 198/240 | 14 | 134/180 |
| 5 | 66/90 | 10 | 198/270 | 15 | 66/90 |

Rays 1, 3 and 9 agree (198/240) because they are one ray shifted by one and two scales (`strike_step`); the same
holds for 2, 6 and 18.

**R4.** The blind-gear law has 0 exceptions on w <= 15 and gears below 1000.

## 4. Mechanism

**Why the covering works.** A gear's strikes on a ray are classes of the scale j mod ord(3 mod p). How the two teeth
sit in that period is fixed by the subgroup <3> mod p:
- when -1 lies in <3> (even order), the left and right teeth are half a period apart;
- when the order is odd, only one tooth can appear.

The covering {5, 7, 13, 73} is built from that structure:
- Gear 7 (order 6, -1 = 3^3) takes one whole class of j mod 3.
- Gear 13 (order 3) takes one class mod 3.
- The third class mod 3 holds four residues mod 12. Gear 5 (order 4, -1 = 3^2) takes two of them. The two left over
  differ by 6 mod 12: they share their class mod 3 and differ by 2 mod 4. That is exactly the spacing of gear 73's
  teeth (order 12, -1 = 3^6).
- CRT on w mod 33215 places all four. So blocking a ray by construction is a property of the subgroups <3> mod p
  and of where +-(6w)^(-1) sits relative to them.

**What R2 shows.** The rays 1, 3 and 7 are closed at every scale to 40, but no finite gear set with L <= 360 and gears
below 10^6 blocks them. Within these caps their closure is not by construction. At each scale they are struck by
gears whose classes do not close up into a period.

**What S1 makes of windowFree.** It becomes: at unboundedly many scales, some M = N_j w with w <= F_j - 2 is a value of
T^j modulo M^2 - 1. Equivalently, one base carries the two members on its two legs. This is another form of the box.
The alignment of both members at one base costs nothing beyond twin primality in the regime.

## 5. Counterpoints and adjudications

1. **R2.**
   - Counterpoint: a longer period or larger gears (the factors of 3^L - 1 above 10^6) could still cover rays 1, 3
     and 7.
   - Adjudication: R2 is FALSE AS STATED at the stated caps, and that is what is recorded. Whether these rays are
     covered at some larger period is OPEN. Within the caps the best coverage stays below the full period (198/240
     for ray 1), so the gap to a covering is measured, not assumed.
2. **The covering blocks, the box needs existence.**
   - Counterpoint: a covering set proves non-existence on a ray, the opposite of what the box needs.
   - Adjudication: it gives the exact meaning of "blocked by construction". The owner's "cannot be blocked by
     construction" is then a property with a definition: a ray with no finite covering. The box needs, at
     unboundedly many scales, an uncovered ray in the window that is open. An uncovered ray is not yet shown to
     open, and that is the next object.
3. **S1 and K35.**
   - Counterpoint: S1 repeats K35 `aligned_iff_twin`.
   - Adjudication: K35 is the sieve-machine form (gear-free in a window). S1 is the tower form, with no gear and no
     prime in its statement. The shape is shared; the objects are different.
4. **The ray test of session 126.** Its refutation and adjudication are in section 0.

## 6. Laws (session 127)

- L88.1, S1: in the regime, twin iff one congruence (M^2 - 1) | T^k(X) - M, with X = 6n for one base carrying both
  members on its two legs. PROVED, `aligned_iff`.
- L88.2, a covering set of a ray: {5, 7, 13, 73} blocks every ray w = 401 mod 33215 at every scale. PROVED,
  `ray_cover`. 192 classes of 33215 are blocked by this set (MEASURED).
- L88.3, the blind-gear law: a gear strikes the ray of w at some scale iff +-(6w)^(-1) lies in <3> mod p; its strikes
  are one or two classes of j mod ord(3 mod p), two exactly when -1 lies in <3>. Written from `tooth_return`; 0
  exceptions (MEASURED).
- FALSE AS STATED: R2 (rays 1, 3, 7 covered with L <= 360, gears < 10^6); the session-126 ray statement with
  ord+-(3 mod p) <= 2j.

## 7. Open items and the next test

- OPEN: windowFree; levelFree n for every base n >= 1.
- OPEN: whether rays 1, 3, 7 are covered at a period above 360 or by gears above 10^6.
- **Next test: the dichotomy of rays.**
  - Pre-register, for w <= 1000: every ray either (a) has a covering with L <= 720 and gears below 10^7, or (b) is
    open at some scale j <= 60.
  - Refutation: a ray in neither class, closed without a covering at these caps. The rays in neither class are the
    object after that.
  - The kernel side: for a ray with no covering at period L, the scales left by its gears below a bound form a
    nonempty union of classes mod L. The question for the box is whether an open scale must sit in it.
- Prior art: the Sierpinski and Riesel problems for k * 2^n -+ 1 (covering sets; numbers with no covering set are
  conjectured to give primes, open).

## 8. Files

- `C:/dev/primes/proofs/LineSK88Ray.lean`.
- `session127_axioms.txt` (1110 lines, 0 errors).
- `session127b.py` / `session127b_out.txt` (R1 classes and the ray of 401; covering search for w = 1..15; R4).
- `unstick_S.md` Part 2 (sections 4 to 6).
