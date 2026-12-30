# Session 172, line S: deepLine as the box, the unstick protocol on it, and the next statement

Child of S171 (`session171.md`: K113 split deepFree n into deepLine and the reach half). Brief of 2026-12-29: make
deepLine the box of line S, give its goal test, run the unstick protocol on it across lines R, Y and S, and
pre-register one statement on deepLine. A reading and construction session: computation only for the goal tests
(`session172a.py`, levels 0 to 6, one bounded pass). Labels: PROVED (kernel or written proof), WRITTEN, COMPUTED,
MEASURED, HEURISTIC. No kernel file: no new general step was proved (section 6).

## 0. Findings first

- **The box is deepLine (K113).** For every j there is a twin column y (1 - 6y and 1 + 6y prime) with 3^j | y. It has
  no base, no tree and no window. Beyond twinUnb it asks that the twin columns enter the class 0 mod 3^j at every j:
  3-adically, that they accumulate at the origin y = 0. The old box levelFree n and every rung down to deepFree n carry
  exactly deepLine as twin content (`level_deep`, `deep_line`, `deep_iff`); reachHalf n sits beside the box as the reach
  question, with no twin content (C42).
- **deepLine passes its goal test (COMPUTED count against a HEURISTIC estimate).** Up to y = 10^7 the twin columns of
  level >= j number 280557, 93304, 30942, 10367, 3417, 1139, 370 for j = 0..6. Against the pair estimate with singular
  series S = 7.920, count / estimate is 1.000, 0.997, 0.992, 0.997, 0.986, 0.986, 0.961. The share at level >= j is 3^-j to within
  4% at 10^7 (0.33257 against 0.33333 at j = 1, 0.00132 against 0.00137 at j = 6). The record's t_1 .. t_10 sit at
  E_j(t_j) = 0.21 to 3.10 expected hits, the spread of a first hit. At every fixed j the estimate diverges like
  X / (3^j ln^2 X), so deepLine is the generic expectation at every level.
- **deepLine at level j is the line's twin statement on the ray y = 3^j w (C44, WRITTEN).** A gear p >= 5 does not
  see the factor 3^j (it is a unit mod p). On the ray it strikes the left member at w = (6 * 3^j)^-1 and the right
  member at w = -(6 * 3^j)^-1 mod p: a mirror pair through the origin w = 0, the K112 mirror offsets read on the ray.
  The ray is the two-tooth machine of the line with each gear's pair separation 3^-(j+1) mod p in place of 3^-1. It
  depends on j only through 3^j mod p, with the period of 9 mod p (K95's P_p).
- **The three lines meet at one place.** Below the square of the gear range q, a column struck by no gear 5..q is
  twin (K93 `twin_iff_gears`). There every stop of the three lines is absent:
  - line Y's parity (P) is not needed: Omega = 1 below q^2, so (S) alone decides;
  - line S's sign identity has S1 = S2 = 0, so T = |U|: the margin is the covering itself (S85 2.3);
  - S170's teeth do not exist: a two-prime member has a factor <= q;
  - S171's tree is not used.
  What is left is a covering statement on the ray, residue-only and position-free: line R's FW exception (S47).
  windowFree and the band fix the gear range to the level's own floor F_j. deepLine is the first box on the line that
  leaves q free.
- **The next statement: RFW, the ray form of FW (pre-registered, not run).** At unboundedly many j there is a gear
  range q such that the longest struck run J_j(q) of the ray machine (gears 5..q, mirror pairs +-(6 * 3^j)^-1) is shorter
  than the ray window W_j(q), the number of w with q < 6 * 3^j w - 1 and 6 * 3^j w + 1 <= q^2.
  - RFW gives deepLine (WRITTEN, decided by K93 `twin_iff_gears` with K113), and so twinUnb (`line_twin`).
  - Goal test (HEURISTIC, on the record's fit J ~ 0.17 q ln^2 q): RFW(j) holds from q = 46, 300, 1465, ..., 16653243
    at j = 1, 2, 3, ..., 10. At the level's own floor q = F_j the same fit gives a run 1.5 to 28 times the window at
    j = 1..10, so a worst-case covering bound fails there. This does not decide windowFree, which holds by count at
    v <= 5.
  - The test T172 (section 5.4) computes J_1 and J_2 over full periods at q = 5..29. It can break the transfer of the
    fit (P1) and RFW(1) at q = 29 (P2).

## 1. Record points (the manager's check of S171, applied)

Written into `session171.md` section 12, `unstick_S.md` section 46, `STATE.md`, `TREE.md` and
`line_S_construction.md`.
1. The manager checked independently: the S171 commit and push (8044b25); K113 rebuilt alone (exit 0, empty log) with
   the same axiom lists; `LineSAxioms.lean` rebuilt (1464 lines, 0 sorryAx, 0 differences); the carrier sides (23, 2)+
   (B = 217, web of L/109 bound 193, union 2768 classes) and (1, 3)- (B = 146, webs of L/10853 and L/244781 with bounds
   4 and 146, union 2050 classes); the endpoint factorizations at w = N - 2 for L = 1..5; the ZLO(6) sizes (546
   segments, largest member 1.046 * 10^10). Not checked: SL3, WB, the level-1 wide percentages, the level-4 bounds, the
   c/k first-layer heuristic.
2. The manager's goal test of the residue part of (b), COMPUTED: the run reached by the walk's layers <= 1, 2, 3, 4
   (where divisibility depends only on the residue of d) is 1, 3, 14, 28 at (23, 2); 1, 6, 12, 58 at (69, 2);
   1, 7, 21, 21 at (1, 3); 1, 1, 7, 10 at (2, 3); 1, 3, 17, 27 at (7, 3); against B = 389, 1536, 542, 327, 9956 and
   deepest layers 13, 14, 12, 13, 19. The residue layers reach t_k at none of the five trees; the run comes from the
   composite partners deep in the walk (C43). The residue route to (b) fails its goal test.
3. "Prime-web bounds 3 to 4343" (S171) measures the bound of the union of the webs W(q) over the primes q of L (the
   closure of the set of L's primes). The manager's per-prime bounds (1, 1, 24 at (23, 2)+; 4, 4, 1 at (1, 3)-) and the
   union bounds on file (24, 4) agree.
4. ZLO(6) is not run here; it stays pre-registered and OPEN. It is an instance at one level and decides no general
   step.

## 2. The new box (item 1; written into `line_S_construction.md` section 13)

    +--------------------------------------------------------------------------------------------------------+
    | OPEN (S172). deepLine: for every j >= 0 there is a column y with 1 - 6y and 1 + 6y both prime and       |
    | 3^j | y.  [KERNEL `deepLine`, LineSK113DeepLine; `sinkCol` K96]                                          |
    | deepLine => twinUnb  [KERNEL `line_twin`].                                                              |
    +--------------------------------------------------------------------------------------------------------+

Beside the box, the reach question: reachHalf n (at unboundedly many k, if a twin column of level >= k exists, one lies
in the tree of m_k) [KERNEL `reachHalf`]. deepFree n iff deepLine and reachHalf n [KERNEL `deep_iff`]. Given deepFree
at one base, deepFree at any other base is reachHalf there [KERNEL `deep_transfer`]. reachHalf has no twin content
(C42).

What the box asks beyond twinUnb (PROVED, from the kernel names).
- twinUnb (K97): for every N a twin column with |y| > N. deepLine: for every j a twin column in the class 0 mod 3^j.
- deepLine => twinUnb: a twin column with 3^j | y has |y| >= 3^j [KERNEL `deep_size`, `nat_lt_three_pow` K83], so
  `line_twin`.
- The converse is not on the record. twinUnb lets the twin columns stay out of 3^j Z from some j on; deepLine forbids
  it. In the 3-adic coordinate, deepLine says the twin columns accumulate at 0 (their levels v_3(y) are unbounded). The
  mirror y -> -y keeps the twin set (1 - 6y and 1 + 6y swap), so they accumulate at 0 from both sides.
- Kernel names the box uses: `deepLine`, `sinkCol`, `line_twin`, `deep_size`, `nat_lt_three_pow`; its known producers:
  `band_line` (bandOpen at unboundedly many v), with `band_open_iff` (K110).

The old box and the chain, each with its K113 relation.
- levelFree n (S122, K83) => keepFree n [WRITTEN, S141] => deepFree n [WRITTEN, S144]; levelFree n => deepFree n
  [KERNEL `level_deep`].
- deepFree n <=> deepLine and reachHalf n [KERNEL `deep_iff`]; deepFree n => deepLine [KERNEL `deep_line`].
- deepFree n => highSink n [KERNEL `deep_high`] => twinUnb [KERNEL `high_twin`]; deepLine => twinUnb [KERNEL
  `line_twin`].
- So each rung from levelFree n to deepFree n implies deepLine, and its twin content is deepLine. highSink n and
  deepLine have no relation in the kernel beyond both giving twinUnb.

## 3. The goal test of deepLine (item 2; `session172a.py`, `session172a_out.txt`)

What the test decides: whether deepLine can hold at every level as a matter of size, that is, whether the expected
number of twin columns of level >= j is unbounded at each j and whether the record's least columns t_j sit where the
estimate puts them. It decides nothing at any level by proof.

### 3.1 The estimate (HEURISTIC)

The columns of level >= j are y = 3^j w, members a w -+ 1 with a = 6 * 3^j. For the pair (a w - 1, a w + 1) the local
factor is 1/(1 - 1/p)^2 at p = 2, 3 (no member is divisible by 2 or 3) and (1 - 2/p)/(1 - 1/p)^2 at p >= 5. The
singular series is S = 4 * (9/4) * (C2 / (3/4)) = 7.920, the same at every j. So
    E_j(X) = S * sum over w <= X / 3^j of 1 / (ln(a w - 1) ln(a w + 1)),
about S X / (3^j ln^2 X). It is unbounded in X at every fixed j: deepLine is the generic expectation at every level.
It is the twin count on the line divided by 3^j: the class 0 mod 3^j costs the factor 3^-j and nothing else, since 3
divides no member.

### 3.2 The count (COMPUTED, members below 6 * 10^7 + 2, exact sieve)

| j | X | count of level >= j, y <= X | E_j(X) | count / E | share of all twin columns | 3^-j |
|---|---|---|---|---|---|---|
| 0 | 10^7 | 280557 | 280665.0 | 1.000 | 1 | 1 |
| 1 | 10^7 | 93304 | 93554.1 | 0.997 | 0.33257 | 0.33333 |
| 2 | 10^7 | 30942 | 31184.4 | 0.992 | 0.11029 | 0.11111 |
| 3 | 10^7 | 10367 | 10394.6 | 0.997 | 0.03695 | 0.03704 |
| 4 | 10^7 | 3417 | 3464.8 | 0.986 | 0.01218 | 0.01235 |
| 5 | 10^7 | 1139 | 1154.9 | 0.986 | 0.00406 | 0.00412 |
| 6 | 10^7 | 370 | 384.9 | 0.961 | 0.00132 | 0.00137 |

The rows at X = 10^3 .. 10^6 are in `session172a_out.txt` (35 rows in all). count / E is 0 to 1.18 where the count is
below 300 (four rows have count 0 against E = 0.1 to 1.6) and 0.958 to 1.019 wherever the count is above 300.

### 3.3 The instances t_1 .. t_10 (record, `session145.md` 4.4)

| j | t_j | members | t_j / 3^j | the estimate's median first hit | E_j(t_j) |
|---|---|---|---|---|---|
| 1 | 3 | (17, 19) | 1 | 3 | 0.950 |
| 2 | 18 | (107, 109) | 2 | 18 | 0.859 |
| 3 | 135 | (809, 811) | 5 | 81 | 1.116 |
| 4 | 1620 | (9719, 9721) | 20 | 405 | 2.374 |
| 5 | 7047 | (42281, 42283) | 29 | 1701 | 2.485 |
| 6 | 23328 | (139967, 139969) | 32 | 6561 | 2.166 |
| 7 | 30618 | (183707, 183709) | 14 | 24057 | 0.884 |
| 8 | 78732 | (472391, 472393) | 12 | 91854 | 0.641 |
| 9 | 78732 | (472391, 472393) | 4 | 334611 | 0.205 |
| 10 | 6200145 | (37200869, 37200871) | 105 | 1180980 | 3.103 |

t_1 .. t_6 are recomputed here by the sieve, 0 differences; t_7 .. t_10 are the record's, not recomputed (levels above 6).
E_j(t_j) lies in 0.21 to 3.10: for a first hit of a Poisson count the 5% to 95% range is 0.05 to 3.0, and only t_10 sits
at its edge.

### 3.4 What it decides

deepLine passes. It is not decided at any level by the test; it is the generic expectation at every level, and the
twin columns spread over the classes mod 3^j as the line's twin set does over the line (share 3^-j, within 4% at 10^7
for j <= 6). The goal test of each candidate statement on deepLine is in section 5.

## 4. The unstick protocol on deepLine (item 3; in full as `unstick_S.md` section 47)

Each line's stop, restated on deepLine. The reading that recurs is the ray y = 3^j w, read with a gear range q free
of the level (C44).

| line | object attacked | stop on the record | read on deepLine |
|---|---|---|---|
| R | W: the active rows do not cover a segment (skeleton 4, 5) | at a named origin a residue statement is a whole-family statement; a proof needs an input that is not a residue (CRT brick); FW is the exception: residue-only and position-free | the ray of 3^j has no named origin: 3^j is a unit mod every gear, so the ray is the line's machine with separations 3^-(j+1); the brick's stop does not apply; what stops is the run bound itself |
| Y | (S) and (P) at both members; CK through 6k | (P) has no digit formula; CK decides a column and produces none | below the square of the range (S) alone decides (Omega = 1); CK's factored part contains 2 * 3^(j+1) for free (the K85 window certificate); (P) arises only when members exceed q^2 |
| S85/86 | the sign margin 2T = \|U\| + sum sigma - 2 S2 | the margin is T > 0 itself; Elliott's hypothesis not read; step (iv) needs relative error below 1/ln c | on members in (q, q^2) S1 = S2 = 0 and T = \|U\|: the margin is the covering; the sign sum carries nothing there |
| S169 | the coupling of the two members | every coupling whose count diverges is the primality of the second member | on the ray the coupling count is the ray's twin count, which diverges at each j (3.2); at one fixed w across j it converges |
| S170 | prime against two-prime tooth below F^3 | the sighted objects (square condition, CK) decide and produce none; depth is blind (CLS) | the teeth exist only because the band fixes q = F_L; below q^2 there are none (TSC's mass is the price of the fixed range) |
| S171 | the side bound; C43 coupling of the splits of d and d +- 2 | no law reads B from the split; (b) has no twin content | deepLine has no tree; d and d + 2 share no gear, each gear's two teeth are the ray's mirror pair |

The idea most lines point at: the covering of the ray window by the gears 5..q, with q free (idea 47-i, RFW). Line R
gives its form (FW, position-free), line Y says why it needs no parity (members below q^2), and line S says why the sign,
tooth and tree objects are not needed there. The second recurring idea is the mirror pair through the origin (47-ii):
each gear's left and right teeth on the ray are reflections through w = 0, so the ray's struck set is symmetric about
the origin column y = 0, and t_j / 3^j - 1 is the struck run from the origin.

## 5. The next statement (item 4): RFW, the ray form of FW

### 5.1 Statement

For j >= 0 and a prime q >= 5, the ray machine M_j(q): column w is struck by gear p (5 <= p <= q) iff p divides
6 * 3^j w - 1 or 6 * 3^j w + 1, that is, w = +-(6 * 3^j)^-1 mod p. J_j(q) is the longest run of consecutive struck
columns over the full period prod p; W_j(q) is the number of w >= 1 with q < 6 * 3^j w - 1 and 6 * 3^j w + 1 <= q^2.

**RFW.** For unboundedly many j there is a prime q with J_j(q) < W_j(q).

- Rung. RFW => deepLine => twinUnb. RFW(j) at one j gives a twin column of level >= j with members in (q, q^2]
  [WRITTEN: the W_j(q) window columns are consecutive; one is struck by no gear 5..q; its members are prime to 6 and to
  every gear <= q and lie in (q, q^2], so both are prime by K93 `twin_iff_gears` applied at w' = 3^j w]. deepLine is
  monotone in j (3^(j+1) | y gives 3^j | y), so unboundedly many j suffice. Then `line_twin`, and with deepLine,
  deepFree n is reachHalf n at every base (`deep_iff`).
- The window (q, q^2] is the certificate's range at the chosen q, not a condition on deepLine; deepLine asks no window.
- RFW(0) is FW (S47, line F's lemma E4, `MaxGapHyp`); RFW does not contain it and is not contained in it (different
  separations, and one q per level instead of every q).
- Prior art, one line: the Jacobsthal function and its two-class form (Iwaniec 1978 for one class, << q^2; the paired
  function h_2 of Ziller and Morack 2017, which bounds every separation vector at once). A worst-case run bound below
  the window is the known run-bound route to the twin statement: RFW(0) at every q is FW, which gives it (line F,
  `proofs/LadderMaxGap.lean`, `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp`). Session 173 does not
  aim at it (record, section 10).

### 5.2 Do K50-K113 decide it?

- The implication RFW => deepLine: decided, from K93 `twin_iff_gears`, K113 `deepLine`, `line_twin`, K96 `sinkCol`
  (WRITTEN above; an assembly with no new step, so no kernel file).
- RFW itself: not decided. No kernel law bounds a struck run below the window at a growing range. The kernel laws that
  bear on it:
  - K112 `gear_strike`: a gear strikes at the mirror offsets of its own column; on the ray, the pair +-(6 * 3^j)^-1.
  - K95 `strike_class`, `period_le_half`, `period_free`: the period of 9 mod p, which makes J_j(q) a function of j mod
    lcm over p <= q of the order of 9 mod p (WRITTEN: the pair {+-(6 * 3^j)^-1} is unchanged when 3^j changes sign mod p).
  - K86 `window_eq`, `window_carry`, `three_free` (the window at q = F_j and the carry of an open column with 3 | w to
    the next scale); K87 `windowFree` is RFW's real-ray form at q = F_j.
  - Outside line S: line F's `windowStatement_of_maxGapHyp`, `TwoTeeth.kill_spacing`, `MergeLaw.interior_gap_mod` (the
    j = 0 machine).

### 5.3 Goal test (written first: what it decides)

It decides whether RFW can hold at unboundedly many j if the longest struck run of the ray machine grows as the record's
fit for the line's machine, J ~ 0.17 q ln^2 q (cards, S47 section 1; J(61) = 179, J(67) = 213). It does not decide the
transfer of the fit to separations 3^-(j+1); T172 tests that.

| j | least q with 0.17 q ln^2 q < (q^2 - q)/(6 * 3^j) | q^2 | t_j | fit / window at q = F_j = 6 * 3^j - 1 |
|---|---|---|---|---|
| 0 | 5 | 25 | - | 0.66 |
| 1 | 46 | 2116 | 3 | 1.54 |
| 2 | 300 | 90000 | 18 | 2.78 |
| 3 | 1465 | 2146225 | 135 | 4.44 |
| 4 | 6332 | 40094224 | 1620 | 6.53 |
| 5 | 25523 | 651423529 | 7047 | 9.03 |
| 6 | 98261 | 9655224121 | 23328 | 11.95 |
| 7 | 366094 | 134024816836 | 30618 | 15.29 |
| 8 | 1330713 | 1770797088369 | 78732 | 19.03 |
| 9 | 4744374 | 22509084651876 | 78732 | 23.19 |
| 10 | 16653243 | 277330502417049 | 6200145 | 27.76 |

HEURISTIC. RFW passes: the needed range is q ~ 3^j ln^2 q, finite at every j, and the window it certifies holds every t_j.
At the level's own floor the worst-case run outgrows the window by a factor of about 0.17 ln^2 F_j (1.5 to 28 at
j = 1..10). A covering bound at q = F_j therefore fails its goal test. windowFree is not touched by this: it asks the real
ray, not the worst phasing, and holds by count at v <= 5 (61 window twins at v = 5, S166).

### 5.4 The test T172 (pre-registered; not run)

Computation, `session173a.py` in the next session: the ray machine M_j(q) for j = 0, 1, 2 and q = 5, 7, 11, 13, 17, 19,
23, 29, over the full period (37182145 columns at q = 23, 1078282205 at q = 29, in chunks of 10^8 with the run carried
across chunk ends and across the period's wrap). The struck set is symmetric under w -> -w, which halves the scan.
- Gate: j = 0 reproduces J(q) = 1, 4, 6, 10, 17, 24, 33, 42 (S47 table).
- P1 (the fit transfers): |J_j(q) - J(q)| <= 0.25 J(q) for j = 1, 2 at every q = 11..29. Breaking instance: one (j, q)
  outside the band. Child if broken: the run as a function of the separation vector, read on the period of 9 mod p
  (idea 47-i(ii)).
- P2 (RFW(1) at q = 29): J_1(29) < W_1(29) = 45. Breaking instance: J_1(29) >= 45. Child if broken: RFW(1) at
  q = 31..47 needs J beyond the record; the goal test's crossing q = 46 is then the target.
- P3 (recorded, not a pass condition): J_2(q) >= W_2(q) at every q <= 29 (W_2(29) = 15), as the goal test expects
  (crossing at q = 300).
- What it proves: no rung (instances at j = 1, 2). It decides whether the worst-case run of the ray machine follows the
  line's, which the goal test assumes.

### 5.5 Filter verdict (section 12 of `unstick_S.md`)

Pass, by P1 of 12.3. The step that keeps every gear up to the square root out of both members is the certificate at
the range q (members below q^2 struck by no gear <= q are prime), and the input that supplies the unstruck column is the
run bound over every phasing of the separation vector at a modulus prod p <= q that grows with the range: not Sh1 (no
fixed modulus), not Sh2 (no depth: 3^j | y is the class, which no gear >= 5 sees), not Sh5 or Sh6. In the blocked model
BM_N an unstruck ray column in the window may still be removed, so BM_N does not have the certificate.

### 5.6 Constraints the next statement respects

- C1, C23, C24: no fixed modulus; the gear range grows (q ~ 3^j ln^2 q); the size cost is the certificate's q^2.
- C17, C18, C20, C21: the window at q = F_j is the special case the goal test rejects for a worst-case bound; CRT decides
  each finite stage (each q), and the unbounded step is the run bound, not CRT.
- C19, C26: the fixed-w rays of K95 (M_j = 6 * 3^j w, j varying) are the other ray; RFW's ray is j fixed, w varying.
- C35 to C41: no band, no teeth, no depth separation used.
- C42, C43: no tree, no reach counted.
- C44 (new, WRITTEN): deepLine at level j is the twin statement on the ray y = 3^j w; each gear p >= 5 strikes the ray
  at the mirror pair w = +-(6 * 3^j)^-1 mod p; the ray depends on j only through 3^j mod p. A law on deepLine through the
  gears must read the separation 3^-(j+1) at each gear, and gains nothing from the class 0 mod 3^j itself.

## 6. Proofs written this session

- **C44 (WRITTEN).** For p >= 5, p does not divide 3, so 6 * 3^j is a unit mod p, and p | 6 * 3^j w -+ 1 iff
  w = +-(6 * 3^j)^-1 mod p. The two classes are negatives of each other: a mirror pair through w = 0, the left member's
  class and the right member's. Replacing 3^j by -3^j swaps them, so the pair depends on 3^(2j) = 9^j mod p only, with
  period the order of 9 mod p. (The pair's separation is 2 (6 * 3^j)^-1 = 3^-(j+1) mod p.)
- **RFW(j) => a twin column of level >= j (WRITTEN).** As in 5.1. Assembly of K93 `twin_iff_gears` and the definition
  of `deepLine`; no kernel file, since no new general step.
- **The square-root range removes the sign, tooth and tree objects (WRITTEN).** Below q^2, a member struck by no gear
  <= q has Omega = 1 (S85 lemma `omega_le_two` with c = q: every factor above q and the member below q^2 leaves one
  factor). So S1 = S2 = 0 in S85 2.3, no two-prime tooth exists, and depth is not used.

## 7. Counterpoint and adjudication

- **The selection (RFW).**
  - Counterpoint: RFW is a worst-case covering bound: it asks more than deepLine, which needs only the real ray's
    phasing, and it asks for a run bound of the kind line F has held open since E4 (FW at every q). The sieve's
    two-class lower bound guarantees an opening only in intervals of q^4.266 (DHR sifting limit), far above q^2/3^j.
  - Adjudication: RFW is stronger than deepLine, and that is its use: it is position-free and phase-free, so it is a
    statement about the gears alone, and the real-ray form is deepLine restated (a twin column of level >= j gives q
    with an open ray column in (q, q^2]). Against FW it asks one q per level with a margin q / ln^2 q that grows. The
    sifting limit is a limit of sieve weights (counting); RFW is a covering statement, and its open part is the run
    bound, named exactly. Verdict: RFW selected, CANDIDATE. What would break it: a phasing of the ray machine at every
    q covering W_j(q) columns, for all j >= j_0. Why the system cannot: not yet shown.
- **RFW at the level's own floor (q = F_j), rejected as a worst-case route by the goal test.**
  - Counterpoint: windowFree holds by count at every v computed (61 window twins at v = 5), so the floor range is not
    empty.
  - Adjudication: both stand. The goal test rejects only the worst-case bound at q = F_j (fit / window 1.5 to 28). The
    real ray at q = F_j is windowFree, OPEN, with the S166 count against its A_v form.
- **A single fixed ray across levels (y = 3^j w, w fixed, j varying; C26's ray).**
  - Counterpoint: one w with twin columns at infinitely many j gives deepLine with one structure.
  - Adjudication: its goal test fails: the expected count is the sum over j of S / ln^2(6 * 3^j w), about
    S / (j ln 3)^2, which converges. Not selected (as FBD at one base, S169).
- **ZLO at unboundedly many L (the band route, `band_line`).**
  - Counterpoint: ZLO passed its goal test and holds at L = 3, 4, 5; it is already a statement on deepLine.
  - Adjudication: kept OPEN, not selected. It fixes the range to F_L and works in (F^2, F^3), where the teeth live
    (C39 to C41). RFW frees the range and has no teeth. ZLO(6) is one instance and decides no general step.
- **deepLine's goal test.**
  - Counterpoint: count / E is 0.96 to 1.00 at 10^7, and t_10 sits at E = 3.10, the edge of the first-hit range.
  - Adjudication: the test decides size only; one value at the 5% edge among ten is expected. It passes.

## 8. Open items

- Closed here: the record points; the box (deepLine, with the chain's K113 relations); the goal test of deepLine
  (passes); C44 (written); the square-root range removes the sign, tooth and tree objects (written); the worst-case
  route at q = F_j (fails its goal test).
- Measurement with no structural content: the count / E ratios and the shares 3^-j (3.2); E_j(t_j) (3.3); the q_j of the
  goal test (5.3); SL3, WB and the level-4 bounds (S171).
- The open statement restated: the real ray's open column in (q, q^2] at some q (deepLine at level j restated); the
  sign margin on the ray (T > 0); the coupling count on the ray (S169's divergent couplings); reachHalf (no twin
  content); windowFree (the real ray at q = F_j).
- Open on the part alone: RFW, J_j(q) < W_j(q) at unboundedly many j, one q each. An attack: the one-row step law JL
  and the merge law of line F read on the ray machine (separations 3^-(j+1)); the dependence of J_j(q) on j mod the
  periods of 9; the test T172 (5.4). Also ZLO at unboundedly many L (the band route).

## 9. Files

- `session172.md` (this file); `session172a.py` with `session172a_out.txt`.
- `unstick_S.md` section 47; `line_S_construction.md` section 13 (the new box) and C44 in section 14; `session171.md`
  section 12 (record); `STATE.md`; `TREE.md`.
- No kernel file.

## 10. Record (S173): the manager's check of this session

1. The manager checked independently:
   - this session committed and pushed (be55f45), with no kernel file and proofs/ unchanged;
   - with the manager's own numpy sieve to 6 * 10^7: the 280557 twin columns y <= 10^7, the level counts 280557, 93304,
     30942, 10367, 3417, 1139, 370 (j = 0..6), the shares 0.33257, 0.11029, 0.03695, 0.01218, 0.00406, 0.00132 against
     3^-j, t_1 .. t_6 = 3, 18, 135, 1620, 7047, 23328, and W_1(29) = 45;
   - with a second script: t_1 .. t_8 by direct scan, and w_j = t_j / 3^j = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105 at
     j = 1..10 (t_8 = t_9 = 78732 has level 9; t_10 = 6200145 has level 11);
   - C44 at every prime p = 5..59, j = 0..6 and w from -p to p, with 0 exceptions: p | 6 * 3^j w -+ 1 exactly when
     w = +-(6 * 3^j)^-1 mod p; the struck set is unchanged by w -> -w; no gear strikes w = 0; 3^j -> -3^j swaps the
     pair;
   - W_2(29) = 15, W_0(29) = 135 and W_1(47) = 120, against q^2/(6 * 3^j) = 15.6, 140.2 and 122.7.

   Not checked: the singular series 7.920; the E_j values of 3.3; the q_j table of 5.3; the J(q) gate values of 5.4;
   `line_S_construction.md` section 13 and `unstick_S.md` section 47 read in full.
2. RFW stays pre-registered and OPEN, and T172 is not run. The reasons:
   - T172 is a scan over the full period (1078282205 columns at q = 29) at j <= 2. It decides no general step, and a
     run at larger q would only be a bigger table.
   - RFW's open part is a bound on the longest struck run over every phasing of the gears 5..q. The known bound for
     that run is of order q^2 (5.1). W_j(q) is about q^2/(6 * 3^j), the same order. So RFW asks for that run bound
     below the order of the known bound.
   - RFW(0) at every q is FW, which already gives the twin statement (line F, `proofs/LadderMaxGap.lean`:
     `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp`). The prior-art line of 5.1 now records that a
     worst-case run bound below the window is the known run-bound route, and that session 173 does not aim at it.
3. Sessions since the kernel last moved (K113, session 171): 1 at the end of this session; session 173 makes it 2.
