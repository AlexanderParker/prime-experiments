# Session 173, line S: the origin object on the ray, and the statements built on it

Child of S172 (`session172.md`: deepLine is the box; C44 reads it on the ray y = 3^j w). Brief of 2026-12-30: construct
the object that the mirror pairs through the origin make on the ray, taken at every gear at once (idea 47-S-i), and
pre-register one statement on deepLine built on it that names its rung, passes its goal test and is not deepLine
restated. A reading and construction session. Computation, `session173a.py` with `session173a_out.txt`, covers levels
1 to 6 only, is bounded, and runs no full-period scan and no search. Labels: PROVED (kernel or written proof), WRITTEN,
COMPUTED, MEASURED, HEURISTIC. No kernel file: no new general step was proved (section 7).

## 0. Findings first

- **The origin object is one machine read on nested sublattices (WRITTEN).**
  - Put u = 6y. A gear p >= 5 strikes u exactly when u = +-1 mod p, and this rule is the same at every level.
  - Level j is the sublattice 6 * 3^j Z, so the levels are nested sublattices through u = 0. No gear strikes u = 0,
    because there both members are -1 and 1.
  - At a gear range q, the level-j ray is the level-0 ray dilated by 3^-j mod P_q, where P_q is the product of the
    gears 5..q.
  - Gear by gear, the offset moves by the division map c -> (c + kp)/3 (COMPUTED, 0 exceptions of 78).
  - At a fixed range q the object depends on j only through j mod L_q = lcm ord_p(9) (K95 `strike_class`).
  - The dilation u -> 3^k u maps gear p's strikes onto themselves exactly when p | 9^k - 1. COMPUTED: 0 exceptions at
    those gears for k <= 6; at every other gear 5..47 the strikes move.
- **The class law (WRITTEN, Bezout).**
  - At level j, gear p's left offset is c = (1 + m p)/N_j, where N_j = 6 * 3^j and m = -p^-1 mod N_j. Its right offset
    is p - c.
  - So the first column at which p divides a left member is the column whose left member is m p.
  - Consequence for the level's own leg primes (p = +-1 mod N_j): among the columns w with 0 < w < p - (p +- 1)/N_j,
    the only one such a p divides is its own column, where it is the member itself, not a strike. At
    w = p - (p +- 1)/N_j exactly it divides the other member (strict reading; record point of S174).
- **The fold (WRITTEN; the law of S75 read on the ray).** Column w is open on both legs at level j exactly when the
  left leg is open at w and at -w. The right member at w is minus the left member at -w.
- **The run from the origin (COMPUTED, j = 1..6, both members of all 89 columns factored completely).**
  - The run's 83 struck columns all have at least one real striker (a prime factor p with p^2 <= its member).
  - 33 of the 83 have exactly one real striker.
  - 8 of those 33 are struck by a gear above 29 (31, 43, 71, 31, 137, 41, 167, 73). Each such member is a two-prime
    product p r with p just below its square root, and the column is open to every gear <= 29.
- **The level step (WRITTEN; COMPUTED gate, 0 exceptions of 3606).**
  - The struck set of level j + 1 is the multiples of 3 on the level-j ray, divided by 3.
  - So t_(j+1) >= t_j, with equality exactly when 3 | w_j.
- **The residue run R_j(q) and the certificate.**
  - R_j(q) is the least w >= 1 that no gear 5..q strikes at level j. It is certified at q exactly when
    6 * 3^j R + 1 <= q^2.
  - COMPUTED: it is first certified at q = 5, 11 and 29 for j = 1, 2, 3, the least primes above sqrt(6 t_j + 1). For
    j = 4, 5, 6 it is certified at no q <= 97 (sqrt(6 t_j + 1) = 98.6, 205.6, 374.1).
  - All 60 certified entries are twin columns.
  - WRITTEN: "certified at some q" is deepLine at level j, restated.
- **The candidates (item 2): seven.**
  - Two are deepLine restated: FOLD and ORUN.
  - Three fail their goal tests: LIFT, HOME and COL.
  - Two pass the goal test but are excluded by standing rules:
    - ORB is a run bound below the order of the known bound, the run-bound route of record point 2;
    - ORL is a rate on the first hit that requires a fixed range per level.
- **Selection (item 3): none.** The shadow they share is **the carry**: S75's stop, read on the ray.
  - Each origin construction controls a set of gears fixed by the construction:
    - the gears of M for the images of home;
    - the gears of 9^k - 1 for the lift;
    - the gears <= q for a run bound;
    - none for the fold.
  - A twin column needs every gear up to the square root of its member.
  - The gears in between are controlled only by a run bound in the window zone, or by the primality of both members.
  - On the run from the origin the shadow is visible: the 8 sole-striker columns above range 29 are struck only by a
    gear of the carry.
- **Kernel.** No kernel file. The kernel last moved in session 171. Counting this one, two sessions have passed
  without a kernel move.

## 1. Record points (the manager's check of S172, applied)

Written into `session172.md` section 10, `unstick_S.md` section 47, `STATE.md`, `TREE.md` and
`line_S_construction.md`.

1. **The manager's independent check.** Checked:
   - session 172 committed and pushed (be55f45), with no kernel file and proofs/ unchanged;
   - with the manager's own numpy sieve to 6 * 10^7: the 280557 twin columns y <= 10^7, the level counts 280557, 93304,
     30942, 10367, 3417, 1139, 370, the shares against 3^-j, t_1 .. t_6 = 3, 18, 135, 1620, 7047, 23328, and
     W_1(29) = 45;
   - with a second script: t_1 .. t_8 by direct scan, and the origin values w_j = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105
     at j = 1..10 (t_8 = t_9 = 78732 has level 9; t_10 = 6200145 has level 11);
   - C44 at every prime 5..59, j = 0..6 and |w| <= p, with 0 exceptions: the pair, its mirror symmetry, the open origin,
     and the swap under 3^j -> -3^j;
   - W_2(29) = 15, W_0(29) = 135 and W_1(47) = 120, against q^2/(6 * 3^j) = 15.6, 140.2 and 122.7.

   Not checked: the singular series 7.920; the E_j values of 3.3; the q_j table of 5.3; the J(q) gate values of 5.4;
   `line_S_construction.md` section 13 and `unstick_S.md` section 47 read in full.
2. **RFW stays pre-registered and OPEN, and T172 is not run.** The reasons:
   - T172 is a scan over the full period (1078282205 columns at q = 29) at j <= 2. It decides no general step, and a
     run at larger q would only be a bigger table.
   - RFW's open part is a bound on the longest struck run over every phasing of the gears 5..q. The known bound for
     that run is of order q^2 (Iwaniec 1978; the prior-art line of S172 5.1). W_j(q) is about q^2/(6 * 3^j), the same
     order. So RFW asks for that run bound below the order of the known bound.
   - RFW(0) at every q is FW, which already gives the twin statement (line F, `proofs/LadderMaxGap.lean`:
     `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp`).
   - Prior-art line, now on S172 5.1: a worst-case run bound below the window is the known run-bound route to the twin
     statement. This session does not aim at it.
3. **Sessions since the kernel last moved.** One (session 172) before this one; this is session 173, so two after it.

Memory: every computation here is bounded and runs in seconds. One part was left out by the bound on levels: the
maximum of ORB over all L_q level classes. At q = 29 that is 27714 of the 27720 classes (section 3.6).

## 2. The origin object (item 1)

Notation: N_j = 6 * 3^j. The ray of level j is y = 3^j w, with members N_j w - 1 and N_j w + 1. P_q is the product of
the gears 5..q, and L_q = lcm over p = 5..q of ord_p(9).

### 2.1 One machine, nested sublattices (WRITTEN)

On the u-line (u = 6y), gear p >= 5 strikes u exactly when p | u - 1 or p | u + 1, that is, when u = +-1 mod p. This
rule does not mention the level. Level >= j is the sublattice u in N_j Z, so the levels are the nested sublattices
N_0 Z ⊃ N_1 Z ⊃ N_2 Z ⊃ ..., all through u = 0. At u = 0 the members are -1 and 1, so no gear strikes: the origin is
the column every gear leaves open, at every level. deepLine says that every sublattice carries a point u != 0 with
u - 1 and u + 1 prime. In the 3-adic coordinate these points accumulate at 0.

### 2.2 The gears' offsets: Bezout form, class law, division map (WRITTEN; COMPUTED checks)

- **Bezout form.** Let m be the least positive residue of -p^-1 mod N_j. Then N_j divides 1 + m p, and
  0 < 1 + m p < N_j p. So c_p(j) = (1 + m p)/N_j lies in [1, p - 1], and N_j c - 1 = m p.
  - Gear p's left walk is c + pZ and its right walk is -c + pZ. The right offset is p - c, where the right member is
    (N_j - m) p.
  - COMPUTED: 0 exceptions of 91 (p = 5..47, j = 0..6).
- **Class law.** The column where gear p first divides a left member is the column whose left member is m p, with m
  fixed by the class of p mod N_j. A gear's distance from the origin is about p min(m, N_j - m)/N_j.
  - Take a leg prime of level j, that is p = +-1 mod N_j:
    - for p = -1 mod N_j, m = 1, and the first left column is (p + 1)/N_j, where the left member is p itself;
    - for p = +1 mod N_j, the first right column is (p - 1)/N_j, where the right member is p.
  - Its next visits are at distance p - (p +- 1)/N_j and beyond. So a level-j leg prime strikes no column w with
    0 < w < p - (p +- 1)/N_j other than its own column, where it is the member. At w = p - (p +- 1)/N_j exactly it
    divides the other member: for p = -1 mod N_j the right member there is (N_j - 1) p, for p = +1 mod N_j the left
    member is (N_j - 1) p. (Strict reading, record point of S174; the manager's check: 206 leg primes, j = 1..3,
    p < 3000, 0 exceptions.)
- **Division map.** c_p(j + 1) = 3^-1 c_p(j) mod p. In integers this is (c + k p)/3 with k = -c p^-1 mod 3, which lies
  in [0, p) because c + k p < 3p. COMPUTED: 0 exceptions of 78.

The offsets at p = 5..47 and j = 0..6 (COMPUTED, in full; o_p = min(c, p - c)):

| p | ord_p(9) | c_p(0..6) | o_p(0..6) |
|---|---|---|---|
| 5 | 2 | 1, 2, 4, 3, 1, 2, 4 | 1, 2, 1, 2, 1, 2, 1 |
| 7 | 3 | 6, 2, 3, 1, 5, 4, 6 | 1, 2, 3, 1, 2, 3, 1 |
| 11 | 5 | 2, 8, 10, 7, 6, 2, 8 | 2, 3, 1, 4, 5, 2, 3 |
| 13 | 3 | 11, 8, 7, 11, 8, 7, 11 | 2, 5, 6, 2, 5, 6, 2 |
| 17 | 8 | 3, 1, 6, 2, 12, 4, 7 | 3, 1, 6, 2, 5, 4, 7 |
| 19 | 9 | 16, 18, 6, 2, 7, 15, 5 | 3, 1, 6, 2, 7, 4, 5 |
| 23 | 11 | 4, 9, 3, 1, 8, 18, 6 | 4, 9, 3, 1, 8, 5, 6 |
| 29 | 14 | 5, 21, 7, 12, 4, 11, 23 | 5, 8, 7, 12, 4, 11, 6 |
| 31 | 15 | 26, 19, 27, 9, 3, 1, 21 | 5, 12, 4, 9, 3, 1, 10 |
| 37 | 9 | 31, 35, 24, 8, 15, 5, 14 | 6, 2, 13, 8, 15, 5, 14 |
| 41 | 4 | 7, 16, 19, 20, 34, 25, 22 | 7, 16, 19, 20, 7, 16, 19 |
| 43 | 21 | 36, 12, 4, 30, 10, 32, 25 | 7, 12, 4, 13, 10, 11, 18 |
| 47 | 23 | 8, 34, 27, 9, 3, 1, 16 | 8, 13, 20, 9, 3, 1, 16 |

The o_p of gears 5, 7, 13 and 41 repeat with period ord_p(9) = 2, 3, 3 and 4, as K95 `strike_class` says.

### 2.3 The dilation and the level period (WRITTEN from K95; COMPUTED checks)

- **The ray as a dilation.** Let O_j(q) be the set of w that no gear 5..q strikes at level j. Then w is in O_j(q)
  exactly when N_j w is in T_q, the q-open points of the u-line. So O_(j+1)(q) = {w : 3w in O_j(q)}, and mod P_q (where
  3 is a unit) O_(j+1) = 3^-1 O_j. Each level is the level-0 ray dilated by 3^-j.
- **The lift.** By K95 `strike_class`, if p | (6 * 3^i w)^2 - 1 then for every j, p | (6 * 3^j w)^2 - 1 exactly when
  ord_p(9) | j - i. So:
  - u -> 3^k u maps gear p's strikes onto themselves exactly when ord_p(9) | k, that is, when p | 9^k - 1;
  - at a gear not dividing 9^k - 1, a struck (i, w) gives an unstruck (i + k, w).
- **The level period.** At range q, O_(j + L_q)(q) = O_j(q) and R_(j + L_q)(q) = R_j(q) for every j. The origin
  object at a fixed range is periodic in the level.

COMPUTED (levels j and j + k <= 6, |w| <= 300):

| k | gears >= 5 dividing 9^k - 1 | exceptions of the lift there | gears 5..47 outside that set whose strikes move |
|---|---|---|---|
| 1 | none | 0 of 0 | 13 of 13 |
| 2 | 5 | 0 of 3005 | 12 of 12 |
| 3 | 7, 13 | 0 of 4808 | 11 of 11 |
| 4 | 5, 41 | 0 of 3606 | 11 of 11 |
| 5 | 11, 61 | 0 of 2404 | 12 of 12 |
| 6 | 5, 7, 13, 73 | 0 of 2404 | 10 of 10 |

### 2.4 The mirror and the fold (WRITTEN)

- The left member at -w is N_j (-w) - 1 = -(N_j w + 1), minus the right member at w. So the struck set is symmetric
  about w = 0, and w is open on both legs exactly when the left leg is open at w and at -w.
- On the line (j = 0) this is S75's law ("aligned iff the left leg is open at n and at -n") and S74's
  `aligned_iff_twin` (K35). It holds unchanged at every level, since the level enters only through N_j.
- COMPUTED: S_j = -S_j at range 97, j = 0..6, |w| <= 300, 0 exceptions of 4207, and the origin is struck at no level.
- The fold w -> w^2 turns the two members into one: column w is struck by p exactly when p | N_j^2 w^2 - 1, the left
  member of the line column 6 y^2 (S126). One leg, read at w and at -w, holds the whole twin question.

### 2.5 The run from the origin, every column (COMPUTED, in full)

Columns w = 1..w_j at level j = 1..6, both members factored completely (no cap: the largest member is 139969). A
striker is a prime factor of a composite member; it is a real striker when p^2 <= its member. The least striker's
offset o_p(j) is printed: the striker's walk passes w, at 83 of 83 struck columns.

```
1 1 | 17 = 17 | 19 = 19 | - | 0 | open (twin)
2 1 | 53 = 53 | 55 = 5*11 | 5:R 11:R | 2 | 5, o=1
2 2 | 107 = 107 | 109 = 109 | - | 0 | open (twin)
3 1 | 161 = 7*23 | 163 = 163 | 7:L 23:L | 2 | 7, o=1
3 2 | 323 = 17*19 | 325 = 5^2*13 | 17:L 19:L 5:R 13:R | 4 | 5, o=2
3 3 | 485 = 5*97 | 487 = 487 | 5:L 97:L | 2 | 5, o=2
3 4 | 647 = 647 | 649 = 11*59 | 11:R 59:R | 2 | 11, o=4
3 5 | 809 = 809 | 811 = 811 | - | 0 | open (twin)
4 1 | 485 = 5*97 | 487 = 487 | 5:L 97:L | 2 | 5, o=1
4 2 | 971 = 971 | 973 = 7*139 | 7:R 139:R | 2 | 7, o=2
4 3 | 1457 = 31*47 | 1459 = 1459 | 31:L 47:L | 2 | 31, o=3
4 4 | 1943 = 29*67 | 1945 = 5*389 | 29:L 67:L 5:R 389:R | 4 | 5, o=1
4 5 | 2429 = 7*347 | 2431 = 11*13*17 | 7:L 347:L 11:R 13:R 17:R | 5 | 7, o=2
4 6 | 2915 = 5*11*53 | 2917 = 2917 | 5:L 11:L 53:L | 3 | 5, o=1
4 7 | 3401 = 19*179 | 3403 = 41*83 | 19:L 179:L 41:R 83:R | 4 | 19, o=7
4 8 | 3887 = 13^2*23 | 3889 = 3889 | 13:L 23:L | 2 | 13, o=5
4 9 | 4373 = 4373 | 4375 = 5^4*7 | 5:R 7:R | 2 | 5, o=1
4 10 | 4859 = 43*113 | 4861 = 4861 | 43:L 113:L | 2 | 43, o=10
4 11 | 5345 = 5*1069 | 5347 = 5347 | 5:L 1069:L | 2 | 5, o=1
4 12 | 5831 = 7^3*17 | 5833 = 19*307 | 7:L 17:L 19:R 307:R | 4 | 7, o=2
4 13 | 6317 = 6317 | 6319 = 71*89 | 71:R 89:R | 2 | 71, o=13
4 14 | 6803 = 6803 | 6805 = 5*1361 | 5:R 1361:R | 2 | 5, o=1
4 15 | 7289 = 37*197 | 7291 = 23*317 | 37:L 197:L 23:R 317:R | 4 | 23, o=8
4 16 | 7775 = 5^2*311 | 7777 = 7*11*101 | 5:L 311:L 7:R 11:R 101:R | 5 | 5, o=1
4 17 | 8261 = 11*751 | 8263 = 8263 | 11:L 751:L | 2 | 11, o=5
4 18 | 8747 = 8747 | 8749 = 13*673 | 13:R 673:R | 2 | 13, o=5
4 19 | 9233 = 7*1319 | 9235 = 5*1847 | 7:L 1319:L 5:R 1847:R | 4 | 5, o=1
4 20 | 9719 = 9719 | 9721 = 9721 | - | 0 | open (twin)
5 1 | 1457 = 31*47 | 1459 = 1459 | 31:L 47:L | 2 | 31, o=1
5 2 | 2915 = 5*11*53 | 2917 = 2917 | 5:L 11:L 53:L | 3 | 5, o=2
5 3 | 4373 = 4373 | 4375 = 5^4*7 | 5:R 7:R | 2 | 5, o=2
5 4 | 5831 = 7^3*17 | 5833 = 19*307 | 7:L 17:L 19:R 307:R | 4 | 7, o=3
5 5 | 7289 = 37*197 | 7291 = 23*317 | 37:L 197:L 23:R 317:R | 4 | 23, o=5
5 6 | 8747 = 8747 | 8749 = 13*673 | 13:R 673:R | 2 | 13, o=6
5 7 | 10205 = 5*13*157 | 10207 = 59*173 | 5:L 13:L 157:L 59:R 173:R | 5 | 5, o=2
5 8 | 11663 = 107*109 | 11665 = 5*2333 | 107:L 109:L 5:R 2333:R | 4 | 5, o=2
5 9 | 13121 = 13121 | 13123 = 11*1193 | 11:R 1193:R | 2 | 11, o=2
5 10 | 14579 = 61*239 | 14581 = 7*2083 | 61:L 239:L 7:R 2083:R | 4 | 7, o=3
5 11 | 16037 = 7*29*79 | 16039 = 43*373 | 7:L 29:L 79:L 43:R 373:R | 5 | 7, o=3
5 12 | 17495 = 5*3499 | 17497 = 17497 | 5:L 3499:L | 2 | 5, o=2
5 13 | 18953 = 11*1723 | 18955 = 5*17*223 | 11:L 1723:L 5:R 17:R 223:R | 5 | 5, o=2
5 14 | 20411 = 20411 | 20413 = 137*149 | 137:R 149:R | 2 | 137, o=14
5 15 | 21869 = 19*1151 | 21871 = 21871 | 19:L 1151:L | 2 | 19, o=4
5 16 | 23327 = 23327 | 23329 = 41*569 | 41:R 569:R | 2 | 41, o=16
5 17 | 24785 = 5*4957 | 24787 = 7*3541 | 5:L 4957:L 7:R 3541:R | 4 | 5, o=2
5 18 | 26243 = 7*23*163 | 26245 = 5*29*181 | 7:L 23:L 163:L 5:R 29:R 181:R | 6 | 5, o=2
5 19 | 27701 = 27701 | 27703 = 13*2131 | 13:R 2131:R | 2 | 13, o=6
5 20 | 29159 = 13*2243 | 29161 = 11^2*241 | 13:L 2243:L 11:R 241:R | 4 | 11, o=2
5 21 | 30617 = 17*1801 | 30619 = 67*457 | 17:L 1801:L 67:R 457:R | 4 | 17, o=4
5 22 | 32075 = 5^2*1283 | 32077 = 32077 | 5:L 1283:L | 2 | 5, o=2
5 23 | 33533 = 33533 | 33535 = 5*19*353 | 5:R 19:R 353:R | 3 | 5, o=2
5 24 | 34991 = 11*3181 | 34993 = 7*4999 | 11:L 3181:L 7:R 4999:R | 4 | 7, o=3
5 25 | 36449 = 7*41*127 | 36451 = 36451 | 7:L 41:L 127:L | 3 | 7, o=3
5 26 | 37907 = 37907 | 37909 = 167*227 | 167:R 227:R | 2 | 167, o=26
5 27 | 39365 = 5*7873 | 39367 = 39367 | 5:L 7873:L | 2 | 5, o=2
5 28 | 40823 = 40823 | 40825 = 5^2*23*71 | 5:R 23:R 71:R | 3 | 5, o=2
5 29 | 42281 = 42281 | 42283 = 42283 | - | 0 | open (twin)
6 1 | 4373 = 4373 | 4375 = 5^4*7 | 5:R 7:R | 2 | 5, o=1
6 2 | 8747 = 8747 | 8749 = 13*673 | 13:R 673:R | 2 | 13, o=2
6 3 | 13121 = 13121 | 13123 = 11*1193 | 11:R 1193:R | 2 | 11, o=3
6 4 | 17495 = 5*3499 | 17497 = 17497 | 5:L 3499:L | 2 | 5, o=1
6 5 | 21869 = 19*1151 | 21871 = 21871 | 19:L 1151:L | 2 | 19, o=5
6 6 | 26243 = 7*23*163 | 26245 = 5*29*181 | 7:L 23:L 163:L 5:R 29:R 181:R | 6 | 5, o=1
6 7 | 30617 = 17*1801 | 30619 = 67*457 | 17:L 1801:L 67:R 457:R | 4 | 17, o=7
6 8 | 34991 = 11*3181 | 34993 = 7*4999 | 11:L 3181:L 7:R 4999:R | 4 | 7, o=1
6 9 | 39365 = 5*7873 | 39367 = 39367 | 5:L 7873:L | 2 | 5, o=1
6 10 | 43739 = 191*229 | 43741 = 17*31*83 | 191:L 229:L 17:R 31:R 83:R | 5 | 17, o=7
6 11 | 48113 = 13*3701 | 48115 = 5*9623 | 13:L 3701:L 5:R 9623:R | 4 | 5, o=1
6 12 | 52487 = 73*719 | 52489 = 52489 | 73:L 719:L | 2 | 73, o=12
6 13 | 56861 = 7*8123 | 56863 = 101*563 | 7:L 8123:L 101:R 563:R | 4 | 7, o=1
6 14 | 61235 = 5*37*331 | 61237 = 11*19*293 | 5:L 37:L 331:L 11:R 19:R 293:R | 6 | 5, o=1
6 15 | 65609 = 65609 | 65611 = 7^2*13*103 | 7:R 13:R 103:R | 3 | 7, o=1
6 16 | 69983 = 47*1489 | 69985 = 5*13997 | 47:L 1489:L 5:R 13997:R | 4 | 5, o=1
6 17 | 74357 = 74357 | 74359 = 23*53*61 | 23:R 53:R 61:R | 3 | 23, o=6
6 18 | 78731 = 131*601 | 78733 = 43*1831 | 131:L 601:L 43:R 1831:R | 4 | 43, o=18
6 19 | 83105 = 5*11*1511 | 83107 = 41*2027 | 5:L 11:L 1511:L 41:R 2027:R | 5 | 5, o=1
6 20 | 87479 = 7*12497 | 87481 = 87481 | 7:L 12497:L | 2 | 7, o=1
6 21 | 91853 = 31*2963 | 91855 = 5*18371 | 31:L 2963:L 5:R 18371:R | 4 | 5, o=1
6 22 | 96227 = 41*2347 | 96229 = 7*59*233 | 41:L 2347:L 7:R 59:R 233:R | 5 | 7, o=1
6 23 | 100601 = 29*3469 | 100603 = 37*2719 | 29:L 3469:L 37:R 2719:R | 4 | 29, o=6
6 24 | 104975 = 5^2*13*17*19 | 104977 = 113*929 | 5:L 13:L 17:L 19:L 113:R 929:R | 6 | 5, o=1
6 25 | 109349 = 43*2543 | 109351 = 11*9941 | 43:L 2543:L 11:R 9941:R | 4 | 11, o=3
6 26 | 113723 = 113723 | 113725 = 5^2*4549 | 5:R 4549:R | 2 | 5, o=1
6 27 | 118097 = 7*16871 | 118099 = 17*6947 | 7:L 16871:L 17:R 6947:R | 4 | 7, o=1
6 28 | 122471 = 122471 | 122473 = 13*9421 | 13:R 9421:R | 2 | 13, o=2
6 29 | 126845 = 5*23*1103 | 126847 = 7*18121 | 5:L 23:L 1103:L 7:R 18121:R | 5 | 5, o=1
6 30 | 131219 = 11*79*151 | 131221 = 131221 | 11:L 79:L 151:L | 3 | 11, o=3
6 31 | 135593 = 135593 | 135595 = 5*47*577 | 5:R 47:R 577:R | 3 | 5, o=1
6 32 | 139967 = 139967 | 139969 = 139969 | - | 0 | open (twin)
```

- Columns with exactly one real striker: 0 of 0 (j = 1), 1 of 1, 3 of 4, 9 of 19, 11 of 28 and 9 of 31; 33 of 83 in
  all. Those columns, as (j, w, gear): (2,1,5) (3,1,7) (3,3,5) (3,4,11) (4,1,5) (4,2,7) (4,3,31) (4,10,43) (4,11,5)
  (4,13,71) (4,14,5) (4,17,11) (4,18,13) (5,1,31) (5,6,13) (5,9,11) (5,12,5) (5,14,137) (5,15,19) (5,16,41) (5,19,13)
  (5,22,5) (5,26,167) (5,27,5) (6,2,13) (6,3,11) (6,4,5) (6,5,19) (6,9,5) (6,12,73) (6,20,7) (6,26,5) (6,28,13).
- Eight of them are struck by a gear above 29: (4,3,31) 1457 = 31 * 47; (4,10,43) 4859 = 43 * 113; (4,13,71)
  6319 = 71 * 89; (5,1,31) 1457; (5,14,137) 20413 = 137 * 149; (5,16,41) 23329 = 41 * 569; (5,26,167)
  37909 = 167 * 227; (6,12,73) 52487 = 73 * 719. Each is open to every gear <= 29 and closed by one two-prime member.
  These are the teeth of S170, met at the origin with a free range.

### 2.6 From level j to level j + 1 (WRITTEN; COMPUTED)

- Column w of level j + 1 is column 3w of level j. The struck set of level j + 1 is (S_j ∩ 3Z)/3 (COMPUTED at range 97,
  j = 0..5, |w| <= 300, 0 exceptions of 3606).
- The run at level j + 1 is the multiples of 3 on the level-j ray up to 3 w_(j+1). For example, level-5 columns 1..28
  are level-4 columns 3, 6, ..., 84, and 1457 is column 3 of level 4 and column 1 of level 5.
- So t_(j+1) >= t_j, and t_(j+1) = t_j exactly when 3 | w_j. In the record this happens twice at j <= 10: w_8 = 12 gives
  t_8 = t_9 = 78732, and w_10 = 105 gives t_10 = t_11 = 6200145 (level 11).
- The gears' offsets move by the division map (2.2). The origin stays open, and the mirror is kept.

### 2.7 The residue run R_j(q) and the certificate (COMPUTED, in full)

R_j(q) is the least w >= 1 that no gear 5..q strikes at level j. It is marked * when 6 * 3^j R + 1 <= q^2, so that its
members, being prime to every gear <= q and below q^2, are prime (K93 `twin_iff_gears`).

| q | j = 1 | j = 2 | j = 3 | j = 4 | j = 5 | j = 6 |
|---|---|---|---|---|---|---|
| 5 | 1* | 2 | 1 | 2 | 1 | 2 |
| 7 | 1* | 2 | 4 | 3 | 1 | 2 |
| 11 | 1* | 2* | 5 | 3 | 1 | 2 |
| 13 | 1* | 2* | 5 | 3 | 1 | 5 |
| 17 | 4* | 2* | 5 | 3 | 1 | 5 |
| 19 | 4* | 2* | 5 | 3 | 1 | 12 |
| 23 | 4* | 2* | 5 | 3 | 1 | 12 |
| 29 | 4* | 2* | 5* | 3 | 1 | 12 |
| 31 | 4* | 2* | 5* | 10 | 14 | 12 |
| 37 | 4* | 2* | 5* | 10 | 14 | 12 |
| 41 | 4* | 2* | 5* | 10 | 14 | 12 |
| 43 | 4* | 2* | 5* | 13 | 14 | 12 |
| 47 | 4* | 2* | 5* | 13 | 14 | 12 |
| 53 | 4* | 2* | 5* | 13 | 14 | 12 |
| 59 | 4* | 2* | 5* | 13 | 14 | 12 |
| 61 | 4* | 2* | 5* | 13 | 14 | 12 |
| 67 | 4* | 2* | 5* | 13 | 14 | 12 |
| 71 | 6* | 2* | 5* | 20 | 14 | 12 |
| 73 | 6* | 2* | 5* | 20 | 14 | 32 |
| 79 | 6* | 2* | 5* | 20 | 14 | 32 |
| 83 | 6* | 2* | 5* | 20 | 14 | 32 |
| 89 | 6* | 2* | 5* | 20 | 14 | 32 |
| 97 | 6* | 2* | 5* | 20 | 14 | 32 |

- All 60 certified entries are twin columns with both members above q. Of these, 41 are w_j. The other 19 are later
  twin columns at j = 1, where w_1's members 17 and 19 are themselves gears <= q.
- First certified at q = 5, 11, 29 for j = 1, 2, 3, the least primes above sqrt(6 t_j + 1) = 4.4, 10.4, 28.5.
- For j = 4, 5, 6 there is no certificate at q <= 97 (sqrt(6 t_j + 1) = 98.6, 205.6, 374.1).
- R_j(q) rises with q: each new gear can only strike. It stops at w_j once the certificate holds, and R_5(q) = 1 for
  q <= 29 because column 1457 is open to every gear <= 29 (the tooth 31 * 47).
- **ORUN is deepLine at level j, restated (WRITTEN).**
  - If R_j(q) is certified at some q, it is a twin column of level >= j (K93).
  - Conversely, given a twin column y = 3^j w (y >= 3), take q to be the least prime above sqrt(6y + 1). Both members
    are primes above q, so w is in O_j(q), R_j(q) <= w and 6 * 3^j R + 1 <= 6y + 1 < q^2.

### 2.8 What the object is

Mechanism, in one paragraph. Every gear p >= 5 lays one pair of walks on the u-line, at u = +-1 mod p, the same at
every level. A level is the sublattice 6 * 3^j Z through the open origin. Reading the walks on a sublattice dilates
them by 3^-j: gear by gear the offsets move by the division map, and gear p returns after ord_p(9) levels. The struck
set of every level is symmetric about the origin, and the origin is open at every level. Near the origin a gear sits
at distance about p min(m, N_j - m)/N_j, with m fixed by the class of p mod N_j; the level's own leg primes stay away
except at their own columns. The run from the origin ends at the first column where both members are prime. The
blocks in it are made either by small gears or by a single gear just below the member's square root, which is a
tooth.

Prior art, one line: the leg primes of level j are the primes = +-1 mod 2 * 3^(j+1), which split completely in
Q(zeta_(3^(j+1)))^+ (the line's A_v reading, S150-S163); one leg alone has infinitely many primes at every level
(Dirichlet).

## 3. The candidates (item 2)

Each uses the origin phasing at every gear at once: gear p at the pair +-(6 * 3^j)^-1 mod p, with w = 0 open. The
forms listed as deepLine restated in S172 section 8 are: the real ray's open column in (q, q^2] at some q; the sign
margin on the ray; the coupling count on the ray; windowFree.

### 3.1 FOLD: one leg meets its own mirror image

- Statement. For every j there is w != 0 with the left leg open at w and at -w (both |N_j (+-w) - 1| prime).
- Decided by K50-K113: equivalent to deepLine at level j (2.4, WRITTEN; S74 `aligned_iff_twin` at j = 0).
- Goal test: that of deepLine (passes, S172 3).
- Rung: deepLine itself.
- Against deepLine restated: it is deepLine restated (the coupling on the ray).
- Prior art: none needed.
- Constraints: C44.
- Verdict: restated.

### 3.2 ORUN: the residue run from the origin certified at some range

- Statement. For every j there is q with 6 * 3^j R_j(q) + 1 <= q^2.
- Decided: equivalent to deepLine at level j (2.7, WRITTEN; K93).
- Goal test: COMPUTED, it holds at j = 1, 2, 3 from q = 5, 11, 29; HEURISTIC, as deepLine.
- Rung: deepLine itself.
- Against deepLine restated: it is the first restated form of S172 section 8.
- Constraints: C44.
- Verdict: restated.

### 3.3 LIFT: the level lift carries an open column up

- Statement. For unboundedly many j, a column lifted by u -> 3^(L_q) u from a q-open column is a twin column.
- Decided: the lift itself is decided (K95 `strike_class`, 2.3). A lifted column is open to every gear 5..q, except
  that a member of the original column can return as a factor.
- Goal test, written first: it decides whether a lifted column can be certified by the gears it is open to.
  - It fails (WRITTEN): every gear 5..q divides 9^(L_q) - 1, so 9^(L_q) > M_q, the product of the gears 5..q. For
    q >= 17, M_q > q^4: M_17 = 85085 > 83521, and the next prime q' < 2q <= q^(4/3) keeps it. So
    3^(L_q) > sqrt(M_q) > q^2, and a lifted column of level >= L_q has a member >= 6 * 3^(L_q) - 1 > q^2.
  - COMPUTED at q = 7..29: 3^(L_q) > q^2 at every q (L_q = 6, 30, 30, 120, 360, 3960, 27720).
- Rung: none.
- Against deepLine restated: not restated; it fails its goal test.
- Prior art: the multiplicative order of 3 at every gear (Zsigmondy for the new gears of 9^k - 1).
- Constraints: C19, C26 (a lift fixes w and moves j).

### 3.4 HOME: the images of home under the mirrors

- Statement. For unboundedly many j, a column w in M Z (M a product of gears) is a twin column. Such a column is open
  to the gears of M by construction: the owner's mirror walk from home, about M/2, read on the ray.
- Decided: openness to the gears of M (u = 0 mod p is never struck).
- Goal test, written first: it decides whether a home image can be certified by the gears it is open to.
  - It fails (WRITTEN): the least image at level j >= 1 with M = M_z has member 18 M_z + 1 > z^2 at every z >= 5. For
    z <= 17 this is 18 z > z^2; for z >= 17 it is M_z > z^4.
  - COMPUTED at z = 5..29 (91 against 25, ..., 19409079691 against 841).
  - It is the reach theorem on record (a137: mirror walks guarantee openness exactly for the gears of G, with
    G <= (q^2 + 1)/2 inside the window).
- Rung: none.
- Against deepLine restated: not restated; it fails its goal test.
- Prior art: the primorial columns k q# +- 1.
- Constraints: C17, C18 (window), a137.

### 3.5 COL: one column of the origin across all levels

- Statement. Some fixed w is a twin column at unboundedly many levels (the lift orbit of one column).
- Decided: K95 (`meets_pm`: which rays a gear meets); the statement is OPEN.
- Goal test, written first: it decides whether one column can carry unboundedly many levels by size. It fails
  (HEURISTIC, COMPUTED sums): at w = 1 the expected twin count summed over j is 0.9496 (j = 1), 2.4881 (j <= 10),
  2.9646 (j <= 100) and 2.9964 (j <= 200), with a tail below 0.033. It converges, about S/(ln 3)^2 times the sum of
  1/j^2.
- Rung: it would give deepLine.
- Against deepLine restated: not restated; it fails its goal test (C26, as FBD in S169).
- Prior art: primes of the form 2 * 3^n +- 1.
- Constraints: C19, C26.

### 3.6 ORB: the origin run, uniform over the level orbit at a fixed range

- Statement. There are theta < 2 and q_0 such that for every prime q >= q_0 and every level k, R_k(q) <= q^theta.
- Decided: K95 gives the period, so the maximum over k is a maximum over L_q classes. The bound is not decided.
- Goal test, written first: it decides whether the maximum over L_q origin phasings can stay below q^theta, if each
  R_k(q) behaves as a first hit of density delta_q = prod (1 - 2/p).
  - HEURISTIC, it passes. The maximum is about ln(L_q)/delta_q, and ln L_q <= ln lcm(1..q) ~ q, so it is of order
    q ln^2 q, below q^theta for any theta > 1.
  - COMPUTED at q = 5..29: ln(L_q)/delta_q = 1.2, 4.2, 9.7, 11.5, 18.3, 25.1, 38.7, 51.4, against q^2 = 25 to 841.
    The maximum of R_j(q) over j = 1..6 is 2, 4, 5, 5, 5, 12, 12, 12.
  - The maximum over all L_q classes is not computed (levels above 6 are outside this session's bound; 27714 of 27720
    classes at q = 29).
- Rung: ORB => deepLine (WRITTEN). Given j, take q >= q_0 with q^(2 - theta) >= 6 * 3^j + 1. Then
  6 * 3^j R_j(q) + 1 <= q^2, so a twin column of level >= j exists (K93), and then `line_twin`.
- Against deepLine restated: not restated. It holds at one range for every level, and deepLine does not give it.
  - Against RFW: the phasings are the dilations through the origin (L_q of them, each with w = 0 open), not the
    translates (P_q of them).
- Prior art: the run from any origin is at most the longest struck run, whose known bound is of order q^2 (Iwaniec
  1978). The sieve gives an open column within q^(4.27) (the dimension-2 sifting limit).
- So ORB asks for the origin run below the order of the known bound: the run-bound route of record point 2.
- Constraints: C1, C23, C24, C44.
- Verdict: passes the goal test, excluded by record point 2.

### 3.7 ORL: the run from the origin grows at most like j^3

- Statement. For every j >= 1, w_j <= j^3 (t_j <= 3^j j^3).
- Decided: not decided.
- Goal test, written first: it decides whether the first hit at level j can stay below j^3 at every level by size.
  - HEURISTIC, it passes. The expected number of levels with w_j > j^3 is the sum of exp(-E_j(j^3)) = 0.387, 0.094,
    0.018, 0.0026, ... = 0.5015 over j = 1..30, with the terms from j = 7 on below 1.5 * 10^-6.
  - The record w_1 .. w_10 = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105 is below j^3 at every j.
- Rung: ORL => deepLine.
- Against deepLine restated: not restated, since it is stronger. But it is deepLine with a fixed range per level: it
  requires the first twin column inside w <= j^3. The standing rules forbid requiring an alignment inside a window, and
  a rate on a first hit is a counting rule. It has no mechanism of its own: any proof contains a proof of deepLine.
- Prior art: an effective twin statement in the progressions -1, +1 mod 2 * 3^(j+1); none is known.
- Constraints: C44; the window rule.
- Verdict: passes the goal test, excluded by the standing rules.

## 4. The selection (item 3): none passes; the shadow

No candidate is selected. Each one's reason:

| candidate | built on | reason |
|---|---|---|
| FOLD | the mirror | deepLine restated (WRITTEN equivalence) |
| ORUN | the run from the origin | deepLine restated (WRITTEN equivalence; S172 section 8 first form) |
| LIFT | the dilation 3^(L_q) | goal test fails: the lifted member exceeds q^2 at every q >= 7 (WRITTEN) |
| HOME | the mirrors about M/2 | goal test fails: 18 M_z + 1 > z^2 at every z >= 5 (WRITTEN; reach theorem a137) |
| COL | one column across levels | goal test fails: the expected count converges (about 3.0 at w = 1) |
| ORB | the level orbit at a fixed range | passes the goal test; a run bound below the known order q^2 (record point 2) |
| ORL | the first hit's rate | passes the goal test; requires a fixed range per level; a counting rate with no mechanism |

**The shadow they share: the carry.** Each construction on the origin controls the gears fixed by the construction
and no others:
- the fold controls none, so the coupling of the two members is left whole;
- the lift controls the gears of 9^k - 1;
- the images of home control the gears of M;
- the residue run, ORB and ORL control the gears <= q.

A twin column needs every gear up to the square root of its member. In each case the gears between the controlled
set and that square root are left. Two ways are on the record to control them:
- a run bound in the window zone, where members lie below q^2 and no gear above q can strike: RFW and ORB, the
  run-bound route;
- the primality of both members: FOLD and ORUN, deepLine restated.

This is S75's stop, read on the ray: "the construction stops at the carry: the rows between q and sqrt(6n + 1) are
controlled only in the window zone". On the run from the origin the shadow can be seen (2.5). At range 29, eight
columns of the runs at j = 4, 5, 6 are open to every controlled gear and closed by one gear of the carry. Each such
member is a two-prime product p r with p just below its square root: a tooth (S170).

## 5. Counterpoint and adjudication

- **The selection (none).**
  - Counterpoint: ORB and ORL pass all three tests the brief names: they name a rung, pass their goal tests and are not
    deepLine restated. ORB uses only origin phasings, which is the quantifier the brief asks for, not a worst case over
    arbitrary phasings.
  - Adjudication: both stand as written and both stay OPEN. ORB's phasings are origin phasings, but its open part is a
    bound on a struck run below the order of the known bound, the route of record point 2. It is RFW's question asked
    on L_q phasings in place of P_q. ORL asks for the first twin column inside a fixed range per level, a required
    window. The standing rules exclude both. Verdict: none selected; the shadow is named.
- **FOLD and ORUN as restated.**
  - Counterpoint: the fold is a structural law (a mirror, an origin), the kind the owner asks for.
  - Adjudication: the law is kept as a fact (2.4, WRITTEN). As a statement on deepLine it is deepLine read on one leg,
    and its content is the coupling of the two members (S169). Restated.
- **LIFT's failed goal test.**
  - Counterpoint: the owner's point that the alignment need not land inside the window. The lift gives columns of every
    level L_q, 2 L_q, ... open to every gear <= q by construction, and it cannot be blocked by those gears.
  - Adjudication: both stand. The lift is an alignment for the gears <= q that cannot be blocked by them (WRITTEN), and
    it does not need the window. What it leaves is the gears between q and the square root of a member of size
    3^(L_q) > q^2. These are uncontrolled: a gear p > q strikes (j + k, w) at the k with
    3^k = +-(6 * 3^j w)^-1 mod p, one class mod ord_p(9), which is the fixed-w ray of S127. The failure is the carry,
    not the window.
- **HOME's failed goal test.**
  - Counterpoint: as for LIFT, the images are aligned for the gears of M by construction.
  - Adjudication: as for LIFT. The reach theorem (a137) on record gives the same verdict inside the window, and outside
    it the carry is uncontrolled.
- **COL's failed goal test.**
  - Counterpoint: one column with a structure across levels, the converging kind, would give deepLine with one
    mechanism.
  - Adjudication: the expected count converges (2.9964 through j = 200, tail < 0.033 at w = 1), as at C26 and FBD.
    Not selected.
- **The shadow.**
  - Counterpoint: the carry is a known stop (S75), so naming it adds nothing.
  - Adjudication: what is new is that the origin object, taken at every gear at once, meets the same carry. The
    dilation, the mirror and the class law each control a fixed set of gears, and each leaves the gears above that
    set to the square root. On the run from the origin the carry is seen as single teeth just below the square root.
    That gives the next object a place: the teeth of the carry at the origin, at a free range (section 6).

## 6. Constraints and open items

### 6.1 The constraint added (C45, WRITTEN; in `line_S_construction.md` section 14)

C45. The origin object:
- on the u-line every gear strikes u = +-1 mod p at every level, and level j is the sublattice 6 * 3^j Z through the
  open origin;
- at a range q the level-j ray is the level-0 ray dilated by 3^-j mod P_q, periodic in j with period
  L_q = lcm ord_p(9);
- u -> 3^k u is a symmetry of gear p's strikes exactly when p | 9^k - 1;
- gear p's left offset is (1 + m p)/N_j with m = -p^-1 mod N_j;
- w is open on both legs exactly when the left leg is open at w and -w.

A statement on deepLine through the origin controls only the gears its construction fixes. It must say how it
controls the gears between that set and the square root of the member, the carry. A run bound in the window zone is
record point 2's route; the primality of both members is deepLine restated. A lift or a mirror image has its least
member above the square of the controlled range (LIFT, HOME).

The next statement must respect C1 to C45, with C17, C18, C19, C26, C39 to C41 and C44 most in play.

### 6.2 Open items

- **Closed here:**
  - the record points;
  - the origin object: the u-line sublattices, the Bezout form and class law, the division map, the dilation and the
    level period, the fold, the run from the origin, the level step (WRITTEN, with COMPUTED checks at levels <= 6);
  - FOLD and ORUN (restated);
  - LIFT, HOME and COL (goal tests fail);
  - C45.
- **Measurement with no structural content:**
  - the run table (2.5) and its sole-striker counts (33 of 83);
  - the R_j(q) table (2.7);
  - ln(L_q)/delta_q (3.6);
  - the ORL sum 0.5015 (3.7);
  - the COL partial sums (3.5).
- **The open statement restated:**
  - FOLD and ORUN;
  - from S172: the real ray's open column in (q, q^2] at some q, the sign margin on the ray, the coupling count on the
    ray, windowFree.
- **Open on the part alone:**
  - RFW (OPEN, pre-registered, not aimed at, record point 2);
  - ORB (OPEN, not aimed at: the run-bound route);
  - ZLO(6) (pre-registered, OPEN, an instance);
  - the shadow's object, the teeth of the carry at the origin. Exact statement to be built: at level j and range q, the
    columns of the run from the origin that are open to every gear <= q and closed by a single gear p in
    (q, sqrt(member)], with the member p r. By the class law, p r = N_j w -+ 1, so p and r lie in classes mod N_j that
    are inverse up to sign. An attack: read which classes mod N_j the closing gears of the carry occupy at j <= 6
    (2.5's eight instances: 31, 43, 71, 31, 137, 41, 167, 73). Look for a law that fixes them from the gears' offsets,
    with C39 to C41 (S170: the tooth side converges, TSC) as the constraints it must meet.

## 7. Proofs written this session

- **The u-line and the sublattices (WRITTEN).** p | 6y -+ 1 exactly when u = +-1 mod p, with u = 6y. 3^j | y exactly
  when u is in 6 * 3^j Z. At u = 0 the members are -1 and 1.
- **The Bezout form and the class law (WRITTEN).** As in 2.2, from N_j | 1 + m p and 0 < 1 + m p < N_j p.
- **The division map (WRITTEN).** 3 (c + k p)/3 = c + k p = c mod p, and 0 <= (c + k p)/3 < p.
- **The dilation, the lift and the level period (WRITTEN from K95 `strike_class`).** As in 2.3. This is an assembly of
  a kernel law over the gears <= q, so no kernel file.
- **The fold (WRITTEN).** N_j(-w) - 1 = -(N_j w + 1).
- **ORUN iff deepLine at level j (WRITTEN).** As in 2.7.
- **The lift and the home images certify nothing (WRITTEN).**
  - 9^(L_q) > M_q > q^4 for q >= 17, so 3^(L_q) > q^2; COMPUTED at q = 7..13.
  - 18 M_z + 1 > z^2 for z >= 5.
- **ORB => deepLine (WRITTEN).** As in 3.6.

## 8. Files

- `session173.md` (this file); `session173a.py` with `session173a_out.txt`.
- `session172.md` section 10 (record) and its 5.1 prior-art line; `unstick_S.md` section 47 (record note) and section
  48; `line_S_construction.md` (session lines, the note under section 13's ray paragraph, C45 in section 14);
  `STATE.md`; `TREE.md`.
- No kernel file. proofs/ is unchanged.

## 9. Record (S174)

- The manager checked session 173 independently (`session174.md` section 1). Checked:
  - the commit (f9ef007) and that proofs/ is unchanged;
  - w_1 .. w_11 = 1, 2, 5, 20, 29, 32, 14, 12, 4, 105, 35, and the level step at j = 1..10;
  - the run from the origin (89 columns, 83 struck, 33 sole-striker, largest member 139969) and its 8 teeth, factored;
  - R_j(q) (first certified at q = 5, 11, 29 for j = 1, 2, 3; none at j = 4..6 for q <= 97; 60 entries, all twin);
  - the Bezout form (0 of 220, j = 0..4, p < 200);
  - L_q at q = 5..31 with 3^(L_q) > q^2 from q = 7;
  - ORL at j = 1..11;
  - the leg-prime law, strictly (206 leg primes, j = 1..3, p < 3000, 0 exceptions).
- Not checked: the COL sums (2.9964 and the tail); the ORL sum 0.5015; the ORB values ln(L_q)/delta_q; HOME beyond
  z = 5; the division-map count (78) and the mirror count (4207); the text of section 13 of `line_S_construction.md`
  and the STATE.md edits.
- The leg-prime law is now written with the strict distance (2.2, and its line in section 0): no strike at
  0 < w < p - (p +- 1)/N_j other than the prime's own column; at w = p - (p +- 1)/N_j exactly it divides the other
  member, (N_j - 1) p.
- Sessions since the kernel last moved: two (172 and 173). Session 174 moves it (K114, CAP).
- LIFT's and HOME's goal tests (3.3, 3.4) are now kernel instances of CAP at every member >= 361 (`cap_lift`, `cap_le`,
  K114).
