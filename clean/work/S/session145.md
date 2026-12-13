# Session 145, line S: the covering bound of the full reach tree

Child of S144 (`session144.md`). Spawned by primes-ce's observation: the complete level-2 trees hold every column from 1
up to a bound (R_2(23) every column 1..388, R_2(69) every column 1..1535), the level-1 trees do not (R_1(23) misses
2, R_1(34) misses 10). Date: 2026-12-14.

## 0. Record points applied

- TI ("creach m_(k+1) m_k"): FALSE AS STATED by primes-ce's check (R_2(23) and R_2(69) are complete and do not hold
  m_1 = 437943 and m_1 = 11826117). Written into `session144.md` section 8 with counterpoint and adjudication. TI is
  not run.
- The deep-only tree is not complete for deep ends (primes-ce: no twin column of level >= k at (34, 1), (2, 2),
  (7, 2), (8, 2), (9, 2), (11, 2) where the full tree finds 2, 3, 1, 3, 2, 1). Written into `session144.md`
  section 5 beside the composite reading.

## 1. The object

- R_k(n): the full reach tree of the leg column m_k = T^k(6n)/6, read on |x| classes (a column x and its mirror -x
  lie in the same tree: `creach_mirror`, K66).
- **B_k(n)**: the least c >= 1 such that the column c (equivalently -c) is not in R_k(n). R_k(n) holds every
  column of size below B_k(n); the run is 1..B_k(n) - 1.
- Kernel form (K106, `LineSK106Cover.lean`): `coverTo m c` := every column y with |y| < c is in the tree of m.
  B_k(n) is the largest c with `coverTo m_k c`.
- t_k: the least size of a twin column of level >= k (3^k | y and both members prime). t_k >= 3^k (`deep_size`,
  K105).

## 2. What the definition gives (item 2 of the brief)

| statement | K50-K105 | K106 |
|---|---|---|
| every column of R_k(n) of size below B_(k+1)(n) is in R_(k+1)(n) | follows from the definition at once; no named lemma | `cover_link` |
| deepSink n k holds when a twin column of level >= k has size below B_k(n) | follows from the definitions of deepSink and creach; no named lemma | `cover_deep` |
| deepFree n holds when, at unboundedly many k, t_k < B_k(n) | from the line above and the definition of deepFree | `cover_free` |

The link between levels is the one TI does not give: it carries every column of R_k(n) below B_(k+1)(n), and none
above. TI is the special case of it at the column m_k, which lies above B_(k+1)(n) at both refuting bases.

## 3. Pre-registration

### 3.1 Theory: the mechanism of the run, in the tree's own coordinate

A column c is in R exactly when a column x of R carries a member of c: (1 - 6c) or (1 + 6c) divides a member of x.
In offsets from the origin 0: x lies on a tooth of c, x = +-c modulo 6c - 1 or modulo 6c + 1. The four teeth of c
sit at the offsets +c and -c from every multiple of each of its two members. Two consequences shape the run.

- The run is filled from above. A column below c has members of size below 6c - 1 and carries nothing of c; every
  carrier of c is a larger column of R.
- The run is filled by partners. Every divisor of a level-k leg is +-1 mod N_k, so the first layer is deep; a column
  of level < k (column 1 has level 0) is carried by a member that divides no leg: the other member (the partner) of a
  column the walk entered through a factor. The run is the downward web of the partners.

At the bound, B is missed with every proper factor of its members inside the tree (a proper factor is at most a fifth
of the member, so its column is below B). So B is missed in one of two ways:
- prime kind: B has a prime member p that divides no member of R;
- product kind: each member of B is composite, made of members of columns of R, and divides no single member of R.

### 3.2 Statements, each with whether K50-K105 decide it

| id | statement (exact hypothesis) | decided by | breaking instance |
|---|---|---|---|
| M1 | For every step-closed tree R and c >= 1: c in R iff some column x of R, x != +-c, carries a member of c (x on a tooth of c). | K66 (`step_iff_dvd`, `creach_step`, `creach_div`); K106 `cover_tooth`. Prior art: the tooth law (K64 `tooth_law`, K67 `neighbor_tooth_R/L`); a re-derivation, recorded in one line. | a complete tree with B carried by a member of R, or c < B with no carrier |
| M3 | Miss law: if R holds every column below B, every proper factor 1 - 6z of a member of B is a member of a column of R. | K106 `miss_factor` | a prime factor of a member of B whose column is not in R |
| M4 | Opening law: for k >= 1, every column of the first layer of R_k(n) has level >= k; every column of level < k in R_k(n) is carried by a member that divides neither leg. | K101 (`pm_prod`, `member_level`), K89 `tower_deep` | a first-layer column of level < k |
| LA | Two-leg alignment below the bound. For n, k with both leg members T^k(6n) -+ 1 composite, let R^- (R^+) be the tree of the proper divisors of the left (right) leg member, so R_k(n) = {m_k} with R^- and R^+. LA: R^- and R^+ each hold every column below B_k(n). Equivalently every column below B_k(n) is a meeting column of a walk of the left leg and a walk of the right leg (`meet_iff_reach`, K66). | not decided: nothing in K50-K105 relates the split of one leg to the split of the other (C33's stop object is the split of one leg) | a complete tree with a column c < B_k(n) held by one side only |

M1, M3 and M4 are decided; their computation is a check of the script and of the reading. LA is the open law; it is
the owner's alignment read on the run: if LA held with B_k(n) growing, every small column would be a meeting point of
the two legs' walks at every level.

### 3.3 Predictions

- Gates: B_2(23) = 389, B_2(69) = 1536; R_1(23) misses 2; R_1(34) misses 10; class counts as session 144 and
  primes-ce (R_2: 6,175, 21,792, 327,889, 1,167,718, 619,047; R_1 of the 12 gate bases: 8, 12, 9, 9, 14, 7, 10, 7,
  16, 7, 6, 12).
- M1, M3, M4: 0 exceptions at every gate tree and at every level-1 tree of the wide check.
- LA: FALSE AS STATED at level 1 (a level-1 leg has few factors; a side whose leg member has one proper factor
  reaches only the web of that factor's column, and the run of the whole tree can come from the other side alone).
  At the five complete level-2 trees: LA holds (both sides have webs of thousands of columns).
- The opening: the run starts at layer 2 or later in every complete tree with k >= 1 (M4), and is opened by a
  partner.

What refutes: a gate mismatch stops the session (script error). An exception to M1, M3 or M4 is a script or reading
error, not a mathematical refutation (they are proved). LA is refuted by one complete tree with a column below B held
by one side only.

Child if LA is refuted: the side reading of the run (which side carries each column below B, and the per-side bound
B^-(n, k), B^+(n, k)), with the question whether a side's own bound is a law of that side's factors.

### 3.4 Scorecard (filled in after the run; results in section 4)

| id | prediction | result | verdict |
|---|---|---|---|
| gates | as listed | all match: B_2(23) = 389, B_2(69) = 1536, B_1(23) = 2, B_1(34) = 10; class counts as listed | gates pass |
| M1 | 0 exceptions | 0 at the 25 gate trees and the 3,000 wide trees | PROVED (K66, K106 `cover_tooth`); check 0 exceptions |
| M3 | 0 exceptions | 0 and 0 | PROVED (K106 `miss_factor`); check 0 exceptions |
| M4 | 0 exceptions | 0 and 0 | PROVED (K101); check 0 exceptions |
| LA, level 1 | FALSE AS STATED at some tree | FALSE at (2600, 1); wide: FALSE at 2,008 of the 2,065 bases with both legs composite | as predicted |
| LA, level 2 | holds at the five trees | FALSE at all five, and at (2, 2) | prediction FALSE AS STATED |

### 3.5 Gate and method (`session145a.py`)

Complete trees only: R_1(n) for the 12 gate bases of session 144 (23, 69, 184, 377, 422, 550, 630, 737, 856, 1078,
2353, 2675) and (34, 1), (2600, 1); R_2(n) for n = 1, 2, 7, 8, 9, 11 (session 143) and n = 23, 69, 184, 377, 422.
Then the wide check at level 1, bases 1..3000, before any refutation is adjudicated. Breadth-first walk on |x|
classes, every factorization complete (sympy, no cap), twin columns not expanded (they carry only themselves). The
side trees R^- and R^+ are walked the same way from the classes of the proper divisors of each leg member. Per tree:
complete or not, classes, B with the columns around it, the miss kind at B, the run after each layer, the column whose
expansion opens the run and the one whose expansion completes it (level, members, factorizations), the carrier of
every column below B (file `session145a_carriers.txt`), and LA.

## 4. Results (`session145a.py`; `session145a_out.txt`, `session145a_wide.txt`, `session145a_carriers_1.txt` to `_3.txt`)

All 25 gate trees are complete. Every factorization is complete (sympy factorint, no cap). Times: R_2(377) 109 s,
R_2(422) 53 s, R_2(184) 24 s, every other tree under 1 s.

### 4.1 Gates

B_2(23) = 389, B_2(69) = 1536, B_1(23) = 2 (column 2 missed), B_1(34) = 10 (column 10 missed). Classes: R_1 of the 12
gate bases 8, 12, 9, 9, 14, 7, 10, 7, 16, 7, 6, 12; R_2 at 23, 69, 184, 377, 422: 6,175, 21,792, 327,889, 1,167,718,
619,047. All as on record.

### 4.2 The covering bound per tree

| n | k | classes | B | miss kind at B | members of B | run opens (layer, carrier member, divisor) | run completes (layer, carrier member, divisor) | B^- | B^+ | LA |
|---|---|---|---|---|---|---|---|---|---|---|
| 23 | 1 | 8 | 2 | twin | 11, 13 | 2: 1799 = 7 * 257, 7 | 2: same | - | 2 | leg prime |
| 69 | 1 | 12 | 3 | twin | 17, 19 | 2: 141065 = 5 * 89 * 317, 5 | 3: 319 = 11 * 29, 11 | 3 | - | leg prime |
| 184 | 1 | 9 | 3 | twin | 17, 19 | 2: 91 = 7 * 13, 7 | 2: 91, 13 | 3 | - | leg prime |
| 377 | 1 | 9 | 3 | twin | 17, 19 | 2: 35 = 5 * 7, 7 | 4: 451 = 11 * 41, 11 | - | 3 | leg prime |
| 422 | 1 | 14 | 3 | twin | 17, 19 | 2: 4234985 = 5 * 846997, 5 | 2: 3835 = 5 * 13 * 59, 13 | 3 | - | leg prime |
| 550 | 1 | 7 | 3 | twin | 17, 19 | 2: 55 = 5 * 11, 5 | 2: 55, 11 | - | 3 | leg prime |
| 630 | 1 | 10 | 3 | twin | 17, 19 | 3: 335 = 5 * 67, 5 | 3: 335, 5 | 3 | - | leg prime |
| 737 | 1 | 7 | 3 | twin | 17, 19 | 2: 578845 = 5 * 115769, 5 | 2: 149383 = 13 * 11491, 13 | - | 3 | leg prime |
| 856 | 1 | 16 | 3 | twin | 17, 19 | 2: 564175 = 5^2 * 22567, 5 | 4: 4511 = 13 * 347, 13 | 3 | - | leg prime |
| 1078 | 1 | 7 | 2 | twin | 11, 13 | 2: 235 = 5 * 47, 5 | 2: same | 2 | - | leg prime |
| 2353 | 1 | 6 | 2 | twin | 11, 13 | 2: 389800585 = 5 * 77960117, 5 | 2: same | 2 | - | leg prime |
| 2675 | 1 | 12 | 2 | twin | 11, 13 | 2: 305 = 5 * 61, 5 | 2: same | 2 | - | leg prime |
| 34 | 1 | 24 | 10 | twin | 59, 61 | 2: 21385 = 5 * 7 * 13 * 47, 7 | 4: 391 = 17 * 23, 23 | 10 | - | leg prime |
| 2600 | 1 | 296 | 35 | prime | 209 = 11 * 19, 211 | 2: 10470761 = 7^6 * 89, 7 | 6: 24395 = 5 * 7 * 17 * 41, 205 = 5 * 41 | 13 | 35 | FALSE |
| 1 | 2 | 16 | 6 | prime | 35 = 5 * 7, 37 | 2: 146447 = 7 * 20921, 7 | 4: 2987 = 29 * 103, 29 | 6 | - | leg prime |
| 2 | 2 | 116 | 13 | prime | 77 = 7 * 11, 79 | 2: 48385 = 5 * 9677, 5 | 5: 5635 = 5 * 7^2 * 23, 49 | 13 | 8 | FALSE |
| 7 | 2 | 149 | 23 | twin | 137, 139 | 2: 830800936945 = 5 * 7 * 23737169627, 7 | 8: 4235 = 5 * 7 * 11^2, 121 | 23 | - | leg prime |
| 8 | 2 | 281 | 45 | twin, level 2 | 269, 271 | 2: 10694697785 = 5 * 67 * 179 * 178349, 5 | 8: 3419 = 13 * 263, 263 | 45 | - | leg prime |
| 9 | 2 | 52 | 15 | prime | 89, 91 = 7 * 13 | 3: 77 = 7 * 11, 7 | 5: 2401 = 7^4, 49 | 15 | - | leg prime |
| 11 | 2 | 90 | 12 | twin | 71, 73 | 2: 3814559 = 7 * 544937, 7 | 7: 1705 = 5 * 11 * 31, 55 | 12 | - | leg prime |
| 23 | 2 | 6,175 | 389 | prime | 2333, 2335 = 5 * 467 | 2: 539 = 7^2 * 11, 7 | 10: 462593 = 19 * 97 * 251, 1843 = 19 * 97 | 323 | 217 | FALSE |
| 69 | 2 | 21,792 | 1536 | product | 9215 = 5 * 19 * 97, 9217 = 13 * 709 | 2: 200368257756313825549 = 7 * 23 * 397 * 3134819496476897, 7 | 12: 119665 = 5 * 7 * 13 * 263, 9205 = 5 * 7 * 263 | 737 | 703 | FALSE |
| 184 | 2 | 327,889 | 15652 | twin | 93911, 93913 | 2: 208885444183890192413375 = 5^3 * 43 * 107 * 363200076824847107, 5 | 15: 373375 = 5^3 * 29 * 103, 74675 = 5^2 * 29 * 103 | 15652 | 1902 | FALSE |
| 377 | 2 | 1,167,718 | 37330 | product | 223979 = 7^3 * 653, 223981 = 67 * 3343 | 2: 1486452909205 = 5 * 11 * 41 * 11579 * 56929, 5 | 13: 5502625 = 5^3 * 44021, 220105 = 5 * 44021 | 32293 | 19172 | FALSE |
| 422 | 2 | 619,047 | 23061 | product | 138365 = 5 * 27673, 138367 = 179 * 773 | 2: 44907125732785 = 5 * 421 * 21333551417, 5 | 16: 689005 = 5 * 41 * 3361, 137801 = 41 * 3361 | 3298 | 23061 | FALSE |

"leg prime": one leg member is prime, so LA's hypothesis fails; the composite side alone is the whole tree below m_k
and its bound is B. Columns below B missing from a side, at the trees where LA applies: (2600, 1) R^- 10, R^+ 0;
(2, 2) 0, 5; (23, 2) 2 (323, 370), 14; (69, 2) 39, 53; (184, 2) 0, 5,792; (377, 2) 1 (32293), 167; (422, 2) 6,195, 0.
Full lists in `session145a_out.txt`.

The run after each layer (the full rows are in `session145a_out.txt`), level 2:
- n = 23: 0, 0, 2, 13, 27, 103, 204, 306, 306, 306, 388 (layer 10 on).
- n = 69: 0, 0, 5, 11, 57, 121, 347, 436, 601, 1236, 1272, 1272, 1535 (layer 12 on).
- n = 184: 0, 0, 7, 32, 86, 331, 710, 1841, 2963, 5178, 7694, 8328, 11571, 11596, 12445, 15651 (layer 15 on).
- n = 377: 0, 0, 9, 43, 147, 702, 1948, 3589, 6631, 16110, 20706, 27847, 35518, 37329 (layer 13 on).
- n = 422: 0, 0, 4, 17, 115, 298, 908, 1874, 3172, 6558, 10296, 15393, 16871, 18475, 22705, 22966, 23060 (layer 16 on).

Columns below B carried directly by a leg member: 3 of 388, 3 of 1535, 3 of 15651, 5 of 37329, 1 of 23060; 0, 1 or 2
at every smaller tree.

### 4.3 The wide check at level 1, bases 1..3000 (`session145a_wide.txt`, one row per base)

- Every tree complete. M1, M3, M4: 0 exceptions.
- LA: hypothesis fails (a leg member prime) at 935 bases; LA holds at 57; FALSE AS STATED at 2,008. Where LA holds,
  B^- = B^+ = B at all 57 (largest: n = 2776, B = 53).
- B_1(n) runs from 1 (117 bases: column 1 = (5, 7) missed) to 113; the full distribution is in the file's rows.
- Miss kind at B: one prime member 1,557, twin column 1,061, product (both members composite) 382.
- The run opens (column 1 enters) at layer 2 at 2,636 bases, layer 3 at 225, layer 4 at 20, layer 5 at 2; never at
  117.

### 4.4 t_k, the least twin column of level >= k

t_1 = 3 (17, 19), t_2 = 18 (107, 109), t_3 = 135 (809, 811), t_4 = 1620, t_5 = 7047, t_6 = 23328, t_7 = 30618,
t_8 = t_9 = 78732 = 3^9 * 4 (472391, 472393), t_10 = 6200145.

## 5. Mechanism

1. **The run is filled from above, by teeth.** A column c enters R exactly when a larger column x of R lies on a tooth
   of c: x = +-c modulo 6c - 1 or modulo 6c + 1 (M1). The four teeth sit at the offsets +c and -c from every multiple
   of each member of c, from the origin 0. Read backwards: a missed column keeps every column on its teeth out of R,
   so the missed set is closed under multiplying a member by any number +-1 mod 6. Prior art: the tooth law (K64,
   K67); a re-derivation, recorded in one line.
2. **The run is opened by a partner.** For k >= 1 the first layer is deep (M4), so column 1 (level 0) cannot be in
   it. At 23 of 25 gate trees column 1 enters at layer 2: the partner of a first-layer column (the member that does
   not divide the leg) carries 5 or 7. At (630, 1) and (9, 2) it enters at layer 3. Example (34, 1): the leg prime
   21383 sits in column 3564 (level 4); its partner 21385 = 5 * 7 * 13 * 47 opens the run with the divisor 7.
3. **The run is completed deep in the walk, by composite carriers.** At the five complete level-2 trees the last
   column of the run enters at layers 10 to 16, carried by a composite divisor of a partner: 1843 = 19 * 97,
   9205 = 5 * 7 * 263, 74675 = 5^2 * 29 * 103, 220105 = 5 * 44021, 137801 = 41 * 3361. The run grows in plateaus held
   by one missing column (n = 23: 306 for layers 7 to 9, held by column 307, carried at layer 10).
4. **The bound.** At B no member of R is divisible by 6B - 1 or 6B + 1 (M1 check, all members of every tree read).
   Every proper factor of a member of B is a member of a column of R (M3, `miss_factor`). Both kinds occur:
   - prime kind: a prime member outside the tree's primes (n = 23: 2333; twin columns 15652 at n = 184 and 45 at
     (8, 2), which has level 2);
   - product kind: both members composite, made of tree primes, and no single member of R carries either product
     (n = 69: 9215 = 5 * 19 * 97 and 9217 = 13 * 709; n = 377; n = 422).
5. **The two legs.** The joint run is the union of the runs of the two sides' webs. At n = 184 the left side alone
   covers the whole run (B^- = B = 15652, B^+ = 1902); at n = 422 the right side does (B^+ = B = 23061,
   B^- = 3298); at n = 23, 69 and 377 neither side does and the sides fill each other's gaps (n = 23: R^- misses 323
   and 370, R^+ misses 14 columns from 217 on; the two lists are disjoint).
6. **The forced bound at the gate.** A tree with no twin column of level >= k has B_k(n) <= t_k (`cover_deep`, read
   backwards). The 12 level-1 gate bases have no deep end, so B_1(n) <= t_1 = 3: observed 2 or 3 at all 12.

The law, in the tree's intrinsic parameters (the members of the columns reached and their factors): **R holds c iff a
column of R lies on a tooth of c; the run below B is filled from above by partners and their composite divisors; B is
missed with all its proper factors inside R.** PROVED (K66, K101, K106).

## 6. The filter (`unstick_S.md` section 12)

The covering law uses divisibility of the members of the columns reached (products, Sh4) and the factors of partners.
It reaches columns; it does not make a twin pair. The twin columns inside the run are the twin columns the line has
below B (Sh5), and B is a size on the tree (Sh6). In BM_N every twin column above N is removed, and a tree covering
past N holds no twin column above N there. Verdict: reject. The covering bound names no input outside Sh1 to Sh6.

## 7. Counterpoints and adjudications

- **LA at level 2** (my prediction: holds at the five trees). Counterpoint: at n = 184 and 422 one side alone covers
  the whole run, and every side of every level-2 tree covers a long run (B^- and B^+ from 217 to 32293); below
  min(B^-, B^+) every column is a meeting column of a left-leg walk and a right-leg walk. Wide check (level 1,
  1..3000): LA holds at 57 of the 2,065 bases with both legs composite, always with B^- = B^+ = B. Adjudication: LA is
  FALSE AS STATED, first at (2600, 1) (column 13 < 35 not in R^-) and at all five level-2 trees. The alignment below
  min(B^-, B^+) is a definition, not a law; nothing makes the two sides cover the same run. The joint run is a union.
- **LA at level 1** (predicted FALSE): confirmed, 2,008 bases.
- **The covering route to deepFree n.** Counterpoint: B_k(n) grows with the tree (389 to 37330 at level 2), and
  deepSink n 2 holds by covering at n = 7, 8, 23, 69, 184, 377, 422 (B_2 > t_2 = 18), so covering gives deep ends
  without any row or kept step. Adjudication: covering supplies reach only. It gives deepSink n k exactly when a twin
  column of level >= k lies below B_k(n); the existence of such a column is a statement about the line alone, and
  "t_k exists for every k" already gives twin columns of size >= 3^k for every k, which is twinUnb. The covering
  route carries the target inside its remaining statement (section 8).

## 8. What the law gives for deepFree n, and what is open

- PROVED (K106): deepFree n follows when, at unboundedly many k, some twin column of level >= k has size below
  B_k(n) (`cover_free`); deepSink n k fails only if B_k(n) <= t_k.
- The exact statement left: **for unboundedly many k, t_k < B_k(n)**. It splits into
  - (a) t_k exists for every k (twin columns in the class 0 mod 3^k): a statement on the line with no tree in it; it
    implies twinUnb by `deep_size`. This is the open statement restated, in a stronger form.
  - (b) B_k(n) outgrows t_k: a statement on the reach of one base's trees. Measured at k = 2 only (B_2 > 18 at 7 of
    11 complete trees). OPEN.
- So the covering bound moves no part of the difficulty off (a). What it adds is (b) as a clean reach statement: the
  partner web of a level-k leg covers every column below B_k(n).

## 9. Laws and their status

- `cover_tooth`, `miss_factor`, `cover_link`, `cover_deep`, `cover_free`: PROVED (K106, `LineSK106Cover.lean`).
- M1 (tooth form): PROVED (K66, K106); the tooth law of K64/K67, a re-derivation.
- M3 (miss law): PROVED (`miss_factor`).
- M4 (opening law): PROVED (K101 `pm_prod`, `member_level`).
- LA (two-leg alignment below B): FALSE AS STATED, (2600, 1) and the five level-2 trees; wide: 2,008 of 2,065.
- B_k(n) <= t_k when deepSink n k fails: PROVED (`cover_deep`, read backwards); observed at all 12 gate bases.
- TI: FALSE AS STATED (primes-ce, record point).

## 10. Open items and the next test

- CLOSED here: the definition of B_k(n) and its two consequences (K106); M1, M3, M4 (PROVED, 0 exceptions); LA
  (FALSE AS STATED).
- Measurement with no structural content: the sizes of B, the layer profiles, the B distribution at level 1.
- The open statement restated: (a) of section 8.
- OPEN on the part alone: (b), B_k(n) > t_k at unboundedly many k, and the pre-registered child of LA's refutation,
  the side reading.
- Next test (pre-register first): the side bound, the child named in section 3.3. A side tree is the tree of the
  proper divisors of one leg member L, so its bound B(L) is a function of L's split alone. The test: a structural
  law that reads B(L) from the split (which prime factors of L, and which composite divisors, have partners that
  carry the small columns), with the instance that breaks it. Gate: the seven complete trees where LA applies
  ((2600, 1), (2, 2), (23, 2), (69, 2), (184, 2), (377, 2), (422, 2)), then the wide check at level 1. Whether
  K50-K106 decide it is its first item. It works on (b); (a) stays as stated.

## 11. Files

- `work/S/session145.md` (this file).
- `session145a.py` with `session145a_out.txt` (gate, 120 kB), `session145a_wide.txt` (wide check, 253 kB) and the
  carrier lists `session145a_carriers_1.txt` (every tree up to (184, 2), 362 kB), `_2.txt` ((377, 2), 805 kB),
  `_3.txt` ((422, 2), 482 kB); one line per column below B: `c<-x[a|b]`, a the member of c, b the member of x.
- `session145_axioms.txt` (1,411 lines, 0 sorryAx).
- `C:/dev/primes/proofs/LineSK106Cover.lean` (imports `LineSK105Deep`), olean written; `LineSAxioms.lean` extended
  with K106.
