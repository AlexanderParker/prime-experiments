# Session 171, line S: the side bound of one leg member, and statement (b)

Child of S145 (`session145.md`, the side bound pre-registered in sections 3.3 and 10 and never run); the session
before is S170. Brief of 2026-12-29: work statement (b) of session 145 section 8, that the reach tree R_k(n) of one
base covers every column below the least twin column of level >= k at unboundedly many k, starting with the side bound
B(L) of one leg member. Labels: PROVED (kernel or written proof), WRITTEN, COMPUTED, MEASURED, HEURISTIC.

## 0. Findings first

- **The side tree is the mirror walk of numbers (PW, PROVED; 0 exceptions at 14 sides).** From a number d, step to
  its mirror psi(d) across its column's origin 6 col(d) (d +- 2, the other member), then split into divisors; repeat.
  A column is reached iff one of its members is reached, and then both are. Twin pairs are the fixed ends: psi(p) is
  prime and the split adds nothing. One web per maximal divisor: R(L) is the union of W(L/q) over the primes q | L (WU).
- **The bound is carried by the partners of the leg's large divisors, not by the leg's primes (SL2 FALSE AS STATED at
  every side with Omega >= 3: 12 of 12 at the gate trees and level 3, 2531 of 2676 at level 1).** A prime p of the leg
  steps to p +- 2, a number of the size of p, and its web is small. The bound of the prime webs is 3 to 4343 against
  B(L) = 13 to 32293; this range is the bound of the union of the webs W(q) over the primes q of L (the closure of the
  set of L's primes), not of one prime's web (S172 record, section 12). The maximal divisor L/q steps to L/q +- 2, a fresh number of the size of L/q, and that number's
  split carries the run.
- **Which maximal divisor carries it is not read from the split of L (SL1 FALSE AS STATED: 5 of 14 sides, 2 of 4 at
  level 3, 1978 of 4991 at level 1).** It is read from the split of the fresh partner L/q +- 2. At (1, 3) side -, the
  largest divisor L/10853 has a web of 28 classes, bound 4, against 2001 classes, bound 146, for L/244781. The union of
  the webs fills gaps: at (69, 2) side +, the webs have bounds 302 and 517 and the side has 703. SL1 fails more often
  as omega(L) grows: it holds at 81% of the omega = 2 sides at level 1, then 50%, 25%, 13%, 0% for omega = 3, 4, 5, 6.
- **What is missing for a law from the split.** The split of psi(d) = d +- 2 given the split of d: the coupling of the
  two members of one column (S169), at every node of the web. K50-K112 have no law on it (C33, C39).
- **Two measured size laws (MEASURED, counting checks for the goal test).**
  - SL3: B ln B / |R| lies in 0.355 to 0.483 at all 17 trees and sides with |R| >= 1000.
  - WB: the bound of the web of one number d is about d^0.14. Over the 31 webs with d of 16 to 29 digits,
    log B / log d has median 0.139 (range 0.035 to 0.156); the low values are webs whose fresh partner splits into few
    parts.
- **The goal test of (b) favours (b) as a generic expectation (HEURISTIC).** With WB, B_k(n) is at least about
  (L_k/q)^0.14 ~ (6n)^(0.14 * 3^k), doubly exponential in k. t_k is about 3^k k^2. Instances: B_3 > t_3 at n = 1, 2,
  7 (542, 327, 9956 against 135); B_4 >= 89319, 80007, 89453 > t_4 = 1620 at n = 1, 2, 7 (bounded walks).
- **The tree drops out of the twin statement (K113, PROVED in the kernel).**
  - deepFree n holds iff (a) and the reach half (b') (`deep_iff`), and (a) alone gives twinUnb (`line_twin`).
  - (a) does not depend on the base, so deepFree at one base makes deepFree at any other base its reach half alone
    (`deep_transfer`).
  - bandOpen at unboundedly many v gives (a) (`band_line`), and then deepFree n is the reach half at every base
    (`band_deep`).
  - So (b) carries no twin content: the deepFree rung's twin content is exactly (a). The band line (S167 to S170: TT,
    zones, ZLO) works on (a).

## 1. Record points (the manager's check of S170, applied)

1. The manager's independent check of S170, and what was not checked, is recorded in `session170.md` section 11.
2. ZLO(3), ZLO(4), ZLO(5) are recorded as COMPUTED (manager), holds: 20, 60, 182 segments, 0 empty, least counts 2, 2,
   7, with 105, 580, 3410 columns, all twin. That they are twin columns is `zone_twin` (K110). ZLO at unboundedly many L
   stays OPEN. The pre-registered prediction of `session170.md` 7.3 held.
3. Endpoint convention. My band in `session170b.py` is F^2 <= N w + 1 < F^3. It includes w = N - 2, whose right
   member is F^2 = (N - 1)^2, itself a tooth. That accounts for the one-column difference in both counts. The column is
   not aligned at L = 1..5, so the aligned counts agree. Recorded in `session170.md` section 11.
4. The manager's level-3 goal test of (b) (COMPUTED, `session145a.py` walk unchanged, factorization complete) is the
   gate of section 2 here:
   - (7, 2): 149 classes, B_2 = 23 > t_2 = 18;
   - (1, 3): 9626 classes, B_3 = 542 > t_3 = 135, with twin columns of level >= 3 below B at 135, 270, 378, 432;
   - (2, 3): 4662 classes, B_3 = 327;
   - (7, 3): 230049 classes, B_3 = 9956;
   - (1, 4): incomplete after 400 s, 135330 classes, B_4 >= 1428 against t_4 = 1620.

## 2. Pre-registration (written before any computation of this session)

### 2.1 The object, in the tree's own coordinate

- A column c has the members 6c - 1 and 6c + 1, at offsets -1 and +1 from the origin 6c.
- A divisor d > 1 of a member of a reached column is a member of the column col(d) = (d +- 1)/6. Its other member is
  psi(d) = d + 2 when d = 5 mod 6 and d - 2 when d = 1 mod 6: the mirror of d across 6 col(d).
- The side tree of a composite leg member L is the tree of its proper divisors.

### 2.2 Statements, each with whether K50-K112 decide it

| id | statement (exact hypothesis) | decided by | breaking instance |
|---|---|---|---|
| PW | For L composite, coprime to 6: let D(L) be the least set of numbers holding every proper divisor d > 1 of L and closed under (i) d -> every divisor > 1 of d, (ii) d -> psi(d). Then the side tree R(L) is {c : 6c - 1 in D(L)} = {c : 6c + 1 in D(L)}. | decided by the definition of the walk and K66 (`step_iff_dvd`, `creach_div`, `creach_trans`); prior art: none needed, it is the walk read on numbers | a column of the side tree whose member is not in D(L), or the reverse |
| WU | R(L) is the union over the primes q dividing L of W(L/q), the tree of the one number L/q; each W(d) lies in [1, col(d)]. | decided by K66 (`creach_div`, `creach_trans`): every proper divisor divides some L/q | a column of R(L) in no W(L/q) |
| SL1 | Top web: B(L) = B(W(L/q_min)), q_min the least prime factor of L. Hypothesis: L composite with at least two distinct prime factors. | not decided: nothing in K50-K112 compares the webs of two divisors of one number | a side with B(L) > B(W(L/q_min)) |
| SL2 | Prime webs: B(L) = B(union over primes p dividing L of W(p)): the leg's composite divisors add nothing below the bound. Hypothesis: Omega(L) >= 3. | not decided | a side where a composite divisor's web carries a column below B(L) that no prime web carries |
| SL3 | Coverage size (HEURISTIC, a counting check for the goal test only): B ln B / \|R\| lies in [0.30, 0.55] for every complete tree or side tree with \|R\| >= 1000 classes. | not decided; a fit on the eight record trees with \|R\| >= 1000 (0.34 to 0.52) | a complete tree with \|R\| >= 1000 outside the interval |
| DL | deepFree n implies (a): for every j a twin column y with 3^j \| y. And deepFree n holds iff (a) and (b'), where (b') says: at unboundedly many k, if a twin column of level >= k exists, one is in the tree of m_k. | decided by the definitions of deepSink, deepFree (K105) and `pow_dvd_pow`; no named lemma | none expected (a proof) |

### 2.3 Predictions with numbers

- Gate (section 2 of the brief): B_2(23) = 389, B_2(69) = 1536, B_1(23) = 2, B_1(34) = 10. The four level-3 rows of
  section 1 item 4 with their class counts. Any mismatch stops the session (script error).
- PW, WU: 0 exceptions at every side tree computed. My own walk is on numbers (D(L)); the session 145 walk is on
  classes; their column sets must agree.
- SL1: holds at 8 or more of the 14 sides of the seven trees where LA applies, and is FALSE AS STATED at 1 or more. At
  level 1 (wide check, sides with at least two distinct primes): holds at more than half.
- SL2: FALSE AS STATED at 1 or more side with Omega(L) >= 3 among the 14.
- SL3: holds at every side tree with \|R\| >= 1000 among the 14 and at the three level-3 trees.
- Goal test: at level 4 a bounded walk (time cap 900 s per tree, classes cap 2,500,000, every number above 10^30
  factored only to the trial-and-rho limit 10^6, so the tree walked is a subset of R_4(n) and its bound is a lower
  bound) gives B_4(1) > t_4 = 1620. Refuted if the lower bound stays at or below 1620; then the result is inconclusive,
  not a refutation of (b).
- DL: holds (a proof).

What refutes: a gate mismatch is a script error. An exception to PW or WU is a script error (they are decided).
SL1, SL2, SL3 are refuted by their breaking instances. Child if SL1 and SL2 both fail: the side bound read from the
partner chain d -> psi(d) -> divisors, which is the split of psi(d) given the split of d. That is the coupling of the
two members of one column (S169) at every node of the web.

### 2.4 Scorecard (filled after the run, section 4)

| id | prediction | result | verdict |
|---|---|---|---|
| gate | as listed | all 8 trees match in classes and B (section 3) | gate passes |
| PW, WU | 0 exceptions | 0 at the 14 sides checked against the session 145 walk (4 sides above 400,000 classes not cross-checked); WU by construction | decided; check passes |
| SL1 | >= 8 of 14, FALSE at >= 1 | holds 9 of 14, FALSE 5 (first (23, 2) side +); level-3 sides: holds 2 of 4; level 1: holds 3013 of 4991 | FALSE AS STATED, as predicted |
| SL2 | FALSE at >= 1 side with Omega >= 3 | FALSE at all 12 such sides of the 7 trees and the 3 level-3 trees; level 1: FALSE 2531, holds 145 of 2676 | FALSE AS STATED, as predicted |
| SL3 | in [0.30, 0.55] at every tree with \|R\| >= 1000 | 0.355 to 0.483 at all 14 such sides and the 3 level-3 trees (0.355, 0.406, 0.398); level 1: 1 side (0.362) | holds (HEURISTIC check) |
| goal, level 4 | B_4(1) > 1620 (lower bound) | B_4(1) >= 89319; also B_4(2) >= 80007, B_4(7) >= 89453 | as predicted |
| DL | proof | K113: `deep_line`, `deep_iff` and five more, audit 0 sorryAx | PROVED |

## 3. Gate (`session171a.py gate`; `session171a_gate.txt`) [COMPUTED, own code: walk on numbers]

| n | k | classes | complete | B | record (classes, B) | match | twin columns of level >= k below B |
|---|---|---|---|---|---|---|---|
| 23 | 1 | 8 | yes | 2 | (8, 2) | yes | none |
| 34 | 1 | 24 | yes | 10 | (24, 10) | yes | 3 |
| 23 | 2 | 6175 | yes | 389 | (6175, 389) | yes | 18, 45, 72, 135, 270, 333, 378 |
| 69 | 2 | 21792 | yes | 1536 | (21792, 1536) | yes | 18, 45, 72, 135, 270, 333, 378, 432, 495, 612, 675, 693, 747, 828, 837, 1188, 1260 |
| 7 | 2 | 149 | yes | 23 | (149, 23) | yes | 18 |
| 1 | 3 | 9626 | yes | 542 | (9626, 542) | yes | 135, 270, 378, 432 |
| 2 | 3 | 4662 | yes | 327 | (4662, 327) | yes | 135, 270 |
| 7 | 3 | 230049 | yes | 9956 | (230049, 9956) | yes | 28 columns from 135 to 9558 (file) |

t_1 = 3, t_2 = 18, t_3 = 135, t_4 = 1620. Every factorization complete (no cap). The manager's four level-3 rows are
reproduced, including the twin columns 135, 270, 378, 432 below B_3(1).

## 4. The side reading (`session171a.py sides`, `wide`; `session171a_sides.txt`, `session171a_wide.txt`)

### 4.1 One row per side [COMPUTED; every factorization complete]

| n | k | side | omega | Omega | classes | B(L) | top web B | largest web B | prime webs B | SL1 | SL2 | B ln B / \|R\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2600 | 1 | - | 3 | 3 | 76 | 13 | 13 | 13 | 6 | holds | FALSE | 0.439 |
| 2600 | 1 | + | 2 | 2 | 250 | 35 | 35 | 35 | - | holds | - | 0.498 |
| 2 | 2 | - | 3 | 3 | 100 | 13 | 13 | 13 | 3 | holds | FALSE | 0.333 |
| 2 | 2 | + | 2 | 2 | 28 | 8 | 8 | 8 | - | holds | - | 0.594 |
| 23 | 2 | - | 2 | 2 | 4269 | 323 | 323 | 323 | - | holds | - | 0.437 |
| 23 | 2 | + | 3 | 3 | 2768 | 217 | 193 | 193 | 24 | FALSE | FALSE | 0.422 |
| 69 | 2 | - | 2 | 2 | 12528 | 737 | 737 | 737 | - | holds | - | 0.388 |
| 69 | 2 | + | 3 | 3 | 12389 | 703 | 302 | 517 | 4 | FALSE | FALSE | 0.372 |
| 184 | 2 | - | 3 | 3 | 313163 | 15652 | 11270 | 11270 | 4343 | FALSE | FALSE | 0.483 |
| 184 | 2 | + | 4 | 4 | 32358 | 1902 | 209 | 1185 | 17 | FALSE | FALSE | 0.444 |
| 377 | 2 | - | 5 | 5 | 842557 | 32293 | 16682 | 19958 | 20 | FALSE | FALSE | 0.398 |
| 377 | 2 | + | 3 | 3 | 484394 | 19172 | 19172 | 19172 | 2110 | holds | FALSE | 0.390 |
| 422 | 2 | - | 3 | 3 | 65028 | 3298 | 3298 | 3298 | 11 | holds | FALSE | 0.411 |
| 422 | 2 | + | 3 | 3 | 588956 | 23061 | 23061 | 23061 | 543 | holds | FALSE | 0.393 |
| 1 | 3 | - | 3 | 3 | 2050 | 146 | 4 | 146 | 4 | FALSE | FALSE | 0.355 |
| 1 | 3 | + | 4 | 4 | 8487 | 542 | 422 | 422 | 5 | FALSE | FALSE | 0.402 |
| 2 | 3 | + | 2 | 2 | 4661 | 327 | 327 | 327 | - | holds | - | 0.406 |
| 7 | 3 | + | 3 | 3 | 230048 | 9956 | 9956 | 9956 | 340 | holds | FALSE | 0.398 |

(2, 3) side - and (7, 3) side - are prime leg members (no side tree). The webs per maximal divisor, with their classes,
bounds and the columns each web alone holds below B(L), are printed in full in `session171a_sides.txt`. PW is checked
against the session 145 class walk at the 14 sides with at most 400,000 classes: 0 exceptions. Not cross-checked:
(377, 2) both sides and (422, 2) side + (above the cap); their own walk is complete.

### 4.2 Which side and which web carries the columns below B

- At the seven trees of the brief, the sides' bounds against B: (2600, 1) 13 / 35 of 35; (2, 2) 13 / 8 of 13; (23, 2)
  323 / 217 of 389; (69, 2) 737 / 703 of 1536; (184, 2) 15652 / 1902 of 15652; (377, 2) 32293 / 19172 of 37330;
  (422, 2) 3298 / 23061 of 23061. The joint run is the union (session 145, LA FALSE AS STATED).
- Inside one side, the top web (the web of L/q_min) holds every column below B(L) at 9 of 14 sides. The exceptions
  hold 2, 26, 5, 895 and 191 columns outside the top web: (23, 2) +, (69, 2) +, (184, 2) -, (184, 2) +, (377, 2) -.
- The prime webs hold almost nothing. Columns below B(L) missing from the prime webs: 1, 7, 121, 692, 1080, 1799,
  32079, 7170, 3234, 18898 at the ten gate sides with Omega >= 3; 126, 531, 7828 at level 3.

### 4.3 Level 1, bases 1..3000, every composite side (4991 sides; one row each in `session171a_wide.txt`)

| omega(L) | sides | SL1 holds | SL1 FALSE |
|---|---|---|---|
| 2 | 2348 | 1893 | 455 |
| 3 | 1914 | 951 | 963 |
| 4 | 627 | 156 | 471 |
| 5 | 97 | 13 | 84 |
| 6 | 5 | 0 | 5 |

SL2 at the 2676 sides with Omega >= 3: FALSE 2531, holds 145. One level-1 side has |R| >= 1000 (n = 2814: 1058
classes, B = 86, SL3 0.362).

### 4.4 The web bound against the size of its number (WB) [MEASURED, 53 webs of `session171a_sides.txt`]

For a maximal divisor d = L/q, the web W(d) has the bound B(W(d)) and |W(d)| classes. Ratios log B / log d and
log |W| / log d:

| digits of d | webs | log B / log d (median, range) | log \|W\| / log d (median) |
|---|---|---|---|
| 2 to 9 | 15 | 0.111 (0.000 to 0.159) | 0.181 |
| 10 to 15 | 5 | 0.105 (0.101 to 0.136) | 0.181 |
| 16 to 22 | 18 | 0.136 (0.035 to 0.149) | 0.195 |
| 23 to 29 | 13 | 0.146 (0.101 to 0.156) | 0.194 |
| 31 to 32 | 2 | 0.086, 0.125 | 0.121, 0.165 |

The low values are webs whose fresh partner d +- 2 splits into few parts. (1, 3) side -: d = L/10853 (17 digits) has
28 classes, bound 4.

## 5. The goal test of (b)

What it decides, written first: whether B_k(n) can exceed t_k at unboundedly many k at one base, as a size estimate
from the mechanism, plus the bounded instances at levels 1 to 4. It does not decide (a). By K113, (b) carries no twin
content (section 6).

### 5.1 The size estimate [HEURISTIC, from WB and SL3]

- The leg member L_k = T^k(6n) -+ 1 has about (6n)^(3^k) as its size. Its maximal divisors L_k/q are of that size
  divided by a deep prime q >= N_k - 1. Their fresh partners L_k/q +- 2 are of the same size.
- WB: the web of a number d has bound about d^0.14 (median, d of 16 to 29 digits). So B_k(n) >= B(W(L_k/q)) is about
  (6n)^(0.14 * 3^k) / q^0.14: doubly exponential in k.
- t_k, the least twin column in the class 0 mod 3^k: 3, 18, 135, 1620 (t_8 = 78732 = 3^9 * 4, t_10 = 6200145, session
  145). That is about 3^k times a factor that grows like k^2 (the twin density at size 6 * 3^k).
- So (b) holds at every base from some level on, as a generic expectation. It fails at a level only if every maximal
  divisor's web is thin, and a web is thin when its fresh partner is prime or splits into few parts: the low tail of
  WB (log B / log d = 0.035 at (1, 3) side -).
- Counting estimates are checks on a construction, not proof steps. The estimate says where (b) stands; it is no proof.

### 5.2 The bounded instances [COMPUTED]

| level k | t_k | bases with B_k(n) > t_k | bases with B_k(n) <= t_k | source |
|---|---|---|---|---|
| 1 | 3 | wide check: B_1 from 1 to 113 over n <= 3000 | the 12 gate bases with no deep end (B_1 = 2 or 3) and 117 bases with B_1 = 1 | session 145 |
| 2 | 18 | n = 7, 8, 23, 69, 184, 377, 422 (B_2 = 23, 45, 389, 1536, 15652, 37330, 23061) | n = 1, 2, 9, 11 (B_2 = 6, 13, 15, 12) | session 145 |
| 3 | 135 | n = 1, 2, 7 (B_3 = 542, 327, 9956; complete trees) | none of the three | manager; section 3 |
| 4 | 1620 | n = 1, 2, 7: B_4 >= 89319, 80007, 89453 (bounded walks, 2,500,000 classes in 241, 227, 256 s; 8, 5, 9 numbers with a capped factorization) | none of the three | `session171a_l4_*.txt` |

The level-4 walks are bounded: the 900 s or 2,500,000-class cap, smallest number first, and every number above 10^30
factored only to the limit 10^6 (trial division and rho; the factors found are genuine divisors). The walked set is a
subset of R_4(n), so its bound is a lower bound on B_4(n) [PROVED: a subset of the tree misses every column the tree
misses]. All three walks stopped at the classes cap, and the three lower bounds sit where SL3 puts a tree of 2,500,000
classes (0.4 * 2.5 * 10^6 / ln B is about 88,000). So the cap, not the tree, set them. Base 2 has B_2(2) = 13 <= t_2 and
B_4(2) >= 80007 > t_4.

## 6. Proofs

### 6.1 PW and WU (PROVED, written; decided by K66)

- The walk from a column x steps to the column of every divisor d > 1 of a member of x (`step_iff_dvd`, `creach_step`,
  `creach_div`). A column holds both members, and the other member of the column of d is psi(d).
- So the set of members of reached columns is closed under divisors and psi, and it is the least such set holding the
  starting members. A column is reached iff one of its members lies in that set.
- Every proper divisor of L divides some L/q, and the web of L/q holds the webs of its divisors (`creach_trans`).
  That gives WU.
- Each web lies in [1, col(d)], because a divisor of 6c +- 1 is at most 6c + 1.
- One-step unfold: W(d) = {col(d)} together with the webs of the proper divisors of d and the webs of the divisors of
  psi(d). If psi(d) is prime, the partner adds nothing: the web grows beyond the divisor columns of L only through
  composite partners.

### 6.2 K113 `LineSK113DeepLine` (PROVED in the kernel; imports K112; audit `session171_axioms.txt`)

- `deepLine` := for every j a twin column y with 3^j | y: statement (a).
- `reachHalf n` := at unboundedly many k, if a twin column of level >= k exists, one is in the tree of m_k: statement
  (b'), the reach half. (b), t_k < B_k(n), gives it at that k (`cover_half`).
- `deep_line`: deepFree n gives (a). Each deepSink n k gives a twin column with 3^k | y, and 3^j | 3^k for k >= j
  (`pow_dvd_pow`). The manager's written implication is checked and holds.
- `deep_half`, `half_deep`, `deep_iff`: deepFree n iff (a) and (b').
- `deep_transfer`: deepFree at one base makes deepFree at any base n' equivalent to reachHalf n'.
- `line_twin`: (a) gives twinUnb (through `deep_size`, `nat_lt_three_pow`).
- `band_line`: bandOpen at unboundedly many v gives (a) (through `band_open_iff`, K110). `band_deep`: then deepFree n
  iff reachHalf n, at every base.
- Built with `lake env lean --threads=1`, exit 0, empty log; olean written. Audit: `LineSAxioms` 1464 lines, 0
  sorryAx. Axioms: [propext] for the first six; [propext, Classical.choice, Quot.sound] for `line_twin`, `band_line`,
  `band_deep`.

What the kernel says about the chain. Every rung from levelFree n down to deepFree n implies (a) (`level_deep`, then
`deep_line`), and (a) implies twinUnb. So the twin content of the tree route is (a); the tree adds the reach half
(b'), which twinUnb does not need. (a) is the open statement restated, in the class 0 mod 3^j.

## 7. Counterpoint and adjudication

- **SL1 (FALSE AS STATED; first instance (23, 2) side +, B(L) = 217 against the top web's 193).**
  - Counterpoint: the top web holds every column below B at 9 of 14 sides and at 81% of the omega = 2 sides at level 1;
    when it fails, the largest web is close.
  - Adjudication: FALSE AS STATED. Which web is large is read from the split of its fresh partner L/q +- 2, not from q.
    At (1, 3) side - the top web has bound 4 and the second web 146. Kept as a measurement.
- **SL2 (FALSE AS STATED at 12 of 12 gate and level-3 sides with Omega >= 3, 2531 of 2676 at level 1).**
  - Counterpoint: it holds at 145 level-1 sides, and the prime webs open the run (column 1 from a partner divisible by 5
    or 7, M4 of session 145).
  - Adjudication: FALSE AS STATED. A prime p of the leg steps to p +- 2, of the size of p; a composite divisor L/q steps
    to a fresh number of the size of L/q. The 145 sides are small sides, where both are small.
- **SL3 and WB (hold as measurements).**
  - Counterpoint: they make (b) a generic fact, so covering should prove deepFree.
  - Adjudication: they are rates, not proof steps (standing rule). By K113 a proof of (b) gives deepFree only with (a).
    Their low tail (thin webs) is the prime partner, the coupling of the two members: the same object as (a).
- **The reading of (b).**
  - Counterpoint: (b) was set as the one part of the deepFree rung that is not (a), so working it moves the rung.
  - Adjudication: K113 shows it moves no twin content. deepFree n iff (a) and (b'), and (a) alone gives twinUnb.
    (b) is a statement about one base's reach, and twinUnb does not use it. (b) stays OPEN, with the generic
    expectation in its favour (5.1) and the instances of 5.2.
- **The first layer as a source of (a).**
  - Counterpoint: a deep prime p of the leg has a column of level >= k; if p +- 2 is prime, that column is a twin column
    of level >= k, and (a) holds at k.
  - Adjudication: true as a construction (a deep end in the first layer). It needs p +- 2 prime: the primality of the
    other member, the coupling itself. Its expected number per level is about c/k, so the total diverges like log K.
    This is the one-divisibility count of S169 (about 3.2/k per level) [HEURISTIC]. It is the open statement in the
    first-layer coordinate, not a law that the event happens.

## 8. The next statement

### 8.1 Statement: ZLO(6)

ZLO(6): every zone segment 1 <= o <= N_6/8 = 546 at level 6 (N_6 = 4374; w in [oN + o + 2, (o + 1)N - o - 3],
3 not | w) holds a column with both members all-deep at level 6.

- Chain rung. ZLO at unboundedly many L gives bandOpen at those L (`zone_twin`, `band_open_iff`, K110). That gives (a)
  (`band_line`, K113), then twinUnb (`line_twin`, `band_twin_unb`), and deepFree n iff reachHalf n at every base
  (`band_deep`). ZLO(6) is one level of it: a check that can fail.
- Kernel laws on it: K110 (`tooth_strip`, `zone_twin`, `band_open_iff`), K112 (`band_gear_P`, `band_gear_M`), K113
  (`band_line`, `band_deep`). K50-K113 do not decide ZLO(6).
- Filter (section 12): the twin step is `zone_twin`, the band form of P1 (a position certificate on a column whose
  depth is given). The existence of the aligned column passes neither P1 nor P2. As in S170.
- Goal test, written first. What it decides: whether the shortest segment at L = 6 can be empty at the band's rate.
  The shortest segment (o = 546) has about 3N/4 - 4 = 3276 values of w, 2184 of them own-level. The own-level aligned
  density fell 0.0429, 0.0254, 0.0185 at L = 3, 4, 5; at a density near 0.013 the expectation is about 28 columns, and
  a Poisson model gives P(empty) about e^-28 [HEURISTIC].

### 8.2 The test, pre-registered (not run)

- Method: for o = 1..546, list the own-level w in the segment with both members all-deep at L = 6. Members below
  2.4 * 10^6 * 4374 < 1.1 * 10^10; Miller-Rabin is exact there. The composite members are tested through the tooth
  gears G_6, as in `session170b.py`. Print every segment with its count and least column.
- Prediction: 0 empty segments; least count >= 10.
- Breaking instance: an empty segment o. Then ZLO(6) is FALSE AS STATED at o.
- Child if it breaks: ZAL in the record's form (level >= 6) at that segment, read against the strike classes +-N^-1 of
  the non-deep gears.
- Child if it holds: ZLO at every L is the open statement restated in the zones. The next object is a producer of
  depth below F_L^3 landing in a zone (S170 shadow).

## 9. Laws and their status

| name | statement | status |
|---|---|---|
| PW | the side tree is the closure of the proper divisors of L under divisors and the partner map psi(d) = d +- 2 | PROVED, written (K66) |
| WU | R(L) is the union of the webs W(L/q), one per prime q of L | PROVED, written (K66) |
| SL1 | B(L) = B(W(L/q_min)) | FALSE AS STATED, (23, 2) side + and 4 more sides; level 1: 1978 of 4991 |
| SL2 | B(L) = the bound of the prime webs (Omega >= 3) | FALSE AS STATED, every gate and level-3 side; level 1: 2531 of 2676 |
| SL3 | B ln B / \|R\| in [0.30, 0.55] for \|R\| >= 1000 | MEASURED, 17 trees and sides, 0 exceptions (0.355 to 0.483) |
| WB | log B(W(d)) / log d about 0.14 for d of 16 to 29 digits | MEASURED, 31 webs, median 0.139, range 0.035 to 0.156 |
| DL / K113 | deepFree n iff (a) and (b'); (a) gives twinUnb; bandOpen unbounded gives (a) | PROVED, kernel K113 |
| (b) | B_k(n) > t_k at unboundedly many k | OPEN; generic expectation in favour (5.1); B_3 > t_3 at n = 1, 2, 7; level 4 in 5.2 |
| (a) | twin columns in the class 0 mod 3^j for every j | OPEN (the open statement restated) |
| ZLO(6) | section 8.1 | OPEN; test pre-registered (8.2) |

## 10. Open items

- Closed here: PW, WU (PROVED); SL1, SL2 (FALSE AS STATED); the implication deepFree n => (a) and its converse with
  (b') (K113).
- Measurement with no structural content: SL3, WB, the web sizes.
- The open statement restated: (a); also ZLO and bandOpen at every L.
- Open on the part alone: (b) at one base for unboundedly many k (no twin content by K113). The structural law
  missing for it is the split of the fresh partner d +- 2 given the split of d.

## 11. Files

- `session171.md` (this file); `session171a.py` with `session171a_gate.txt`, `session171a_sides.txt`,
  `session171a_wide.txt`, `session171a_l4_1.txt`, `session171a_l4_2.txt`, `session171a_l4_7.txt`;
  `session171_axioms.txt`.
- `C:/dev/primes/proofs/LineSK113DeepLine.lean` (imports `LineSK112GearMirror`), olean written; `LineSAxioms.lean`
  gains its import and nine print lines.

## 12. Record (S172): the manager's check of S171

1. Checked independently by the manager (COMPUTED / PROVED, the manager's own runs):
   - S171 and K113 are committed and pushed (8044b25).
   - `LineSK113DeepLine.lean` rebuilt alone on one thread with its olean written: exit 0, empty log. The axiom audit
     agrees: `deep_line`, `deep_half`, `half_deep`, `deep_iff`, `deep_transfer`, `cover_half` use [propext];
     `line_twin`, `band_line`, `band_deep` use [propext, Classical.choice, Quot.sound]; no sorryAx. The nine statements
     were read, with `twinUnb` and `sinkCol` printed.
   - `LineSAxioms.lean` rebuilt: 1464 output lines, 0 sorryAx, 0 errors, 0 differences from `session171_axioms.txt`.
   - With the `session145a.py` walk unchanged: (23, 2) side +: B(L) = 217; the web of L/109 has bound 193; the union of
     the three webs W(L/q) is the side tree (2768 classes, bound 217). (1, 3) side -: B(L) = 146; the web of L/10853 has
     bound 4 and the web of L/244781 bound 146; the union is the side tree (2050 classes).
   - The endpoint factorizations at w = N - 2 for L = 1..5: right members 17^2, 53^2, 7^2 * 23^2, 5^2 * 97^2,
     31^2 * 47^2 (each (N - 1)^2); left members 7 * 41, 7 * 401, 25919 (prime), 71 * 3313, 1321 * 1607.
   - ZLO(6) sizes: 546 segments; largest member 1.046 * 10^10, below 1.1 * 10^10.
   Not checked by the manager: SL3 and WB; the level-1 wide percentages; the level-4 bounds; the c/k first-layer
   heuristic.
2. The manager's goal test of the residue part of (b) (COMPUTED). At layers <= 2 of the walk, whether a small member
   divides a leg divisor d or its partner d +- 2 depends only on the residue of d. The bound of the run reached by the
   layers <= 1, 2, 3, 4, against B and the deepest layer of the tree:

   | tree | layers <= 1 | <= 2 | <= 3 | <= 4 | B | deepest layer |
   |---|---|---|---|---|---|---|
   | (23, 2) | 1 | 3 | 14 | 28 | 389 | 13 |
   | (69, 2) | 1 | 6 | 12 | 58 | 1536 | 14 |
   | (1, 3) | 1 | 7 | 21 | 21 | 542 | 12 |
   | (2, 3) | 1 | 1 | 7 | 10 | 327 | 13 |
   | (7, 3) | 1 | 3 | 17 | 27 | 9956 | 19 |

   The residue layers reach t_k (18 at k = 2, 135 at k = 3) at none of the five trees. The run comes from the composite
   partners deep in the walk (C43). The residue route to (b) fails its goal test (COMPUTED, manager).
3. The object behind "prime-web bounds 3 to 4343" (section 0 and the table of 4.1, column "prime webs B"): it is the
   bound of the union of the webs W(q) over the primes q of L, computed as the closure of the set of L's primes
   (`session171a.py`, `closure(primes)`). The closure of a set under divisors and psi is the union of the closures of
   its elements, so this is the union of the per-prime webs. The manager's per-prime webs give bounds 1, 1, 24 at
   (23, 2) side + (q = 109, 1621, 102682635161851) and 4, 4, 1 at (1, 3) side - (q = 10853, 244781, 176018980229);
   the union bounds on file, 24 and 4, agree with both readings.
4. ZLO(6) was not run in S172. It stays pre-registered and OPEN. It is an instance at one level: it decides no general
   step, and a run at L = 6 would be a larger table of the same statement.