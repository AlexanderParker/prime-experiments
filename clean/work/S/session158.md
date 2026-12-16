# Session 158, line S: the short form of the window points, read across levels

Child of S157 (`session157.md`; `unstick_S.md` section 30, idea 30-ii). Date: 2026-12-16.

Record point: `session157.md` section 11 now records the manager's independent check of Z_135 and Z_270 and their sine
forms, and the manager's short-form scan (which adds the level-3 window column 837).

Notation. N = 3^(v+1), zeta = zeta_N, c_k = zeta^k + zeta^-k on the full index set k = 0 .. (N - 1)/2 with c_0 = 2,
s_a = zeta^a - zeta^-a, so s_a s_b = c_(a+b) - c_(a-b). K_v = Q(theta_v), n = 3^v embeddings J (1 <= J <= (N - 1)/2,
3 not dividing J). A window point of A_v: Z in O_v with N(1 - Z) + N(1 + Z) = 2, both members prime, below F_v^2,
F_v = 2 * 3^(v+1) - 1 (F_3 = 161, F_4 = 485). By K109 such a pair is a twin of level >= v.

## 1. The form in its own coordinate (written before computing)

**1.1 The four-term form.** Z = c_i + c_j - c_k - c_l = (c_i - c_k) + (c_j - c_l) = s_a s_b + s_c s_d with
a = (i + k)/2, b = (i - k)/2 (k replaced by N - k when i - k is odd), and the other pairing likewise. Each s_a is
lambda^(e) times a cyclotomic unit, lambda = 1 - zeta, e = 3^(v_3(a)); so Z is a sum of two products of
lambda-powers and units. The members of 1 -+ Z are small only when the n embeddings of 1 -+ Z have a small product
while their squares sum to about 9n (four cosines of size 2): the window form is one where the embeddings of 1 - Z and
1 + Z are near 0 or near 1 together at most of the J. This is the mechanism to be read off the five points (section 3).

**1.2 What the level does.** At level v the form has 4 terms and n = 3^v embeddings. A member below F_v^2 requires the
geometric mean of |1 -+ Z|^2 over the embeddings to be at most (F_v^2)^(2/n), which tends to 1 as v grows, while the
arithmetic mean stays at about 9. A fixed number of terms has a fixed arithmetic mean; the geometric mean must fall.
The form the next level needs is one whose embeddings cluster harder: more terms arranged so that 1 -+ Z is a product
of near-units, or a product with a level-dependent factor (s^(v) of LTW).

**1.3 The coset condition as a search coordinate (S157).** Z is a window point for the pair (p, p + 2) iff
Z = 1 mod P and Z = -1 mod Q (P above p, Q above p + 2, both split completely), up to the members' size and primality.
For a signed sum of c_k this is two linear congruences on the chosen indices, read at a root r of the minimal polynomial
of theta_v mod p and a root s mod p + 2 (c_k(r) by the Chebyshev recursion, c_0 = 2). A six-term form splits into two
three-term halves, and the congruences are matched half against half (meet in the middle): complete over the family.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| GATE | the five four-term window points of the brief reproduce (exact norms), and the four-term scan at v = 4 over every index set up to 121 has no window point | no | a point that fails, or a four-term window point at v = 4 |
| LSF6 (the law) | for every v >= 1, A_v has a window point Z = sum of at most six terms eps_t c_(k_t), eps_t = +-1, on the full index set | no | v = 4 with no six-term window point at any of the 26 window columns of level >= 4 |
| LSF6(1620) | at v = 4 there is a six-term window point for 9719, 9721 | no | the complete meet-in-the-middle over six-term forms with no point |
| LREAD | the window points of v = 1, 2, 3 are one form with a level parameter (a rule giving the index set at v from v) | no | no rule reproducing the index sets at v = 2 and 3 from v = 1 |

Predictions: GATE holds. LSF6(1620) holds: the coset condition leaves enough six-term forms that one of them has both
members prime and small. LREAD: the five points fall into one family with an index rule in the 3-adic digits.
If LSF6(1620) fails: test the other level-4 columns in the same family, then the eight-term form in a stated sub-family.

**Scorecard:** section 4.

## 3. Results

Scripts:
- `session158a.py`: modes `points` (the five points read), `scan4 v` (every four-term form), `scanprod v` (every
  product (c_i - c_j)(c_k + c_l)).
- `session158b.py`: signed sums of at most six cosines for one pair, complete by meet in the middle on the coset
  condition.
- `session158c.py`: `session158b` over every window twin of level >= v.

Outputs:
- `session158a_points.txt`, `session158a_scan4_{1,2,3,4}.txt`, `session158a_scanprod_{1,2,3,4}.txt`;
- `session158b_v3_809_h2.txt`, `session158b_v3_{809,1619,2267,2591,5021}_h3.txt`, `session158b_v4_9719_h3.txt`;
- `session158c_out.txt` (v = 1, 2, 3) and `session158c_out_v4.txt`.

Every norm in the tables is exact: the resultant with Phi_N in python-flint, with N_Q(zeta) = N_K^2 and the sign taken
from the embeddings.

**3.1 Gate.**
- The five points reproduce with their members: 19, -17; -107, 109; -809, 811; -1619, 1621; 5023, -5021.
- The four-term scans give the same columns as the manager. The hits are counted with Galois conjugates and signs:

| v | forms tested | hits | columns |
|---|---|---|---|
| 1 | 225 | 12 | y = 3 |
| 2 | 11025 | 54 | y = 18 |
| 3 | 741321 | 162 | 135, 270, 837 (54 each) |
| 4 | 56295009 (every index set up to 121) | **0** | none |

- The meet-in-the-middle search, gated at v = 3 for 809 with halves of at most two terms, finds the S157 point in the
  same coset (theta = 37 mod 811): -c_11 + c_13 - c_30 + c_34.

**3.2 The five points as products (each checked at every embedding to 10^-13; `session158a_points.txt` gives the rest).**

| v | y | Z (manager's index set) | product form | v_lambda(Z) | N(Z) |
|---|---|---|---|---|---|
| 1 | 3 | c_0 + c_1 - c_2 - c_4 | 2(1 + theta_1) = 2 s^(2): the LTW tower point k = 2 (c_2 + c_4 = -c_1) | 1 | -24 |
| 2 | 18 | c_0 + c_1 - c_5 - c_6 | s_3 s_11 c_13 (c_13 = c_((N-1)/2)) | 2 | 9 |
| 3 | 135 | c_1 + c_2 - c_17 - c_39 | -(s_9 s_8 + s_22 s_20) | 1 | 442257 = 3 * 147419 |
| 3 | 270 | c_1 + c_7 - c_17 - c_25 | -s_9 s_12 c_4 | 6 | 729 = 3^6 |
| 3 | 837 | c_1 + c_9 - c_12 - c_38 | -(s_35 s_34 + s_26 s_17) | 2 | 7281 = 3^2 * 809 |

Mechanism of the form: s_a s_b c_c = c_(a+b+c) + c_(a+b-c) - c_(a-b+c) - c_(a-b-c), so a four-term form is a triple
product exactly when the two plus indices and the two minus indices have the same difference (up to sign and
k -> N - k). This holds at v = 2 (y = 18) and at v = 3 (270), and the v = 1 point is the tower itself. The triple
products carry a sine of 3-power index, s_3 at v = 2 and s_9 at v = 3, and v_lambda(Z) is read off those indices:
s_9 s_12 has lambda-valuation 9 + 3 in Q(zeta_81), that is 6 in K_3, and s_3 s_11 has 3 + 1, that is 2 in K_2. The
points 135 and 837 are sums of two sine products with no common factor.

At the embeddings, 1 -+ Z has no clustering. At v = 3 the values |1 -+ Z_J| run from 0.01 to 7, with
T2(1 -+ Z) = 243 = 9n. The members are small because a few embeddings near 0 offset many of size 2 to 6.

**3.3 The growth: six terms (complete for each pair) and the product family (complete over all index sets).**

| v | window twins of level >= v | six-term window points: columns reached | product family (c_i - c_j)(c_k + c_l): columns reached |
|---|---|---|---|
| 1 | 6 (y = 3, 12, 18, 30, 33, 45) | 3 | 3, 30 |
| 2 | 8 (18, 45, 72, 135, 270, 333, 378, 432) | 18, 45, 72, 135, 270 | 18, 45, 333 |
| 3 | 14 | 135, 270, 378, 432, 837, 1188, 1755 (7 of 14; 270 by three distinct elements, 432 by two) | 270 |
| 4 | 26 (1620, 3483, ..., 38637) | **none** (all 26 pairs, 81 cosets each) | **none** (55379643 forms) |

At v = 4 the search for 1620 (9719, 9721) matched 2275331 disjoint pairs of halves over the 81 cosets; 2391688 halves.
The best of them has log(|N(1 - Z)|/p) + log(|N(1 + Z)|/(p + 2)) = 28.55, and the per-coset best runs up to 56.94.
Shortest six-term forms at v = 3 for the columns S157 did not reach:
- 378: -(c_4 + c_14 + c_15 + c_25 + c_35 + c_36), members -2267, 2269;
- 432: c_7 - c_10 + c_14 - c_21 + c_27 - c_31, members -2591, 2593.
So the six-term family answers item 4 of S157: 378 and 432 have window points of A_3.

**3.4 Read across (LREAD).** No index rule carries the points from one level to the next.
- The tower form holds only at v = 1.
- The triple product s_(3^(v-1)) s_b c_c holds at v = 2 (b = 11, c = 13) and v = 3 (b = 12, c = 4, column 270), but not
  at 135 or 837. At v = 4 it is inside the empty four-term scan.
- The same rule does not reach 378 or 432 at v = 3: their shortest forms have six terms and are not triple products.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| GATE | five points and the empty v = 4 four-term scan | reproduced; 0 of 56295009 at v = 4 | holds |
| LSF6 | a window point of at most six signed cosines at every v | holds at v = 1, 2, 3; at v = 4 none on any of the 26 columns (complete family) | **FALSE AS STATED** (v = 4, every level-4 window twin) |
| LSF6(1620) | a six-term point for 9719, 9721 | none; best gap 28.55 nats | FALSE AS STATED (my prediction refuted) |
| LREAD | one form with a level parameter | tower at v = 1, triple product at v = 2 and 270, sums of two products at 135 and 837; no rule | OPEN (not found; no instance refutes some other rule) |
| child | product family at v = 4 | none (55379643 forms) | box result |

## 5. Mechanism

**What changes from v = 3 to v = 4.** For a window point, the sum of log|1 -+ Z_J| over the n = 3^v embeddings equals
log of the member, and the member is below F_v^2. So the mean of log|1 -+ Z_J| over the embeddings is at most
2 log F_v / 3^v:

| v | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| bound on the mean | 1.89 | 0.88 | 0.38 | 0.15 |

A signed sum of t cosines has T2(1 -+ Z) of about (1 + 2t)n, so its embeddings spread over an interval of width about
4t. To have a small mean log, the many embeddings of size 2 to 6 must be offset by a few very close to 0. The numerator
2 log F_v grows like v, while n grows like 3^v; a family whose size is polynomial in 3^v (at most six indices) cannot
keep that offset. Check on the built family: at v = 4 the best coset-matched six-term form for 1620 misses by a
factor of about e^28.5 = 2.5 * 10^12.

**What the found points use.** The points are not generic sums. One is the tower (LTW). Two are triple products whose
lambda-valuation comes from a sine of 3-power index. Two are sums of two sine products. The form a window point needs
at level v keeps 1 -+ Z close to a unit at almost every embedding, so it is multiplicative: 1 - Z is a unit times a
short generator of P, and 1 + Z = 2 - (1 - Z) is again such a product for Q.

Prior art: meet in the middle (Horowitz-Sahni) for the matched search; the size argument is the AM-GM / Minkowski
bound for elements of given norm.

## 6. Counterpoints and adjudications

- **LSF6 (refuted).** Counterpoint 1: the law may hold with a term bound that grows with v (t(v) = 2v + 2 gives 10 terms
  at v = 4). Counterpoint 2: the full index set has relations, so a six-term bound in c_0 .. c_121 is not a bound on the
  element's size. Adjudication: LSF6 as stated is FALSE AS STATED at v = 4 (all 26 window twins of level >= 4, complete
  six-term family). LSF(t(v)) with growing t is OPEN. Section 5 says a growing number of sparse terms does not help:
  more terms widen the spread of the embeddings. The form has to be multiplicative.
- **The four-term form stops at v = 4.** Counterpoint: the triple products could reappear at v = 4 with a sine of index
  27. Adjudication: they are four-term forms, so the empty v = 4 four-term scan covers them. FALSE AS STATED at v = 4.
- **LREAD.** Counterpoint: the five points may be one family after a Galois change at each level. Adjudication: the
  Galois normal forms are the manager's index sets, and no single rule covers 135 and 837 together with the triple
  products. OPEN.

## 7. What it gives

- EW => at v = 3 now holds for 7 of the 14 window twins of level >= 3, among them 378 and 432 (S157's open columns).
  Every point is exact.
- No sparse window form is level-free. LSF6 dies at v = 4, so the converging statement (window points of A_v at
  unboundedly many v) cannot be met by a bounded number of signed cosines. Through K109 the target stays: a
  construction of window points of A_v at every v, multiplicative in form.
- K50-K109 decide none of this session's statements.
- Filter verdict: OPEN.

## 8. Laws

- GATE: holds.
- LSF6: FALSE AS STATED at v = 4 (every level-4 window twin; the complete family of at most six signed cosines).
- The four-term form at v = 4: FALSE AS STATED (manager's scan reproduced). The product family
  (c_i - c_j)(c_k + c_l) at v = 4: none (complete over index sets up to 121).
- EW3 for 378, 432, 1188, 1755: PROVED by instance (exact norms; forms in `session158c_out.txt`). Window twins of
  level >= 3 now proved to be window points of A_3: 135, 270, 378, 432, 837, 1188, 1755.
- LREAD: OPEN.

## 9. Open items

- **Next test (the multiplicative form, at v = 4 for 1620).** 1 - Z = eps pi with pi a short generator of a prime above
  9719 (LLL on the P-lattice in 81 dimensions) and eps a cyclotomic unit chosen by the log-embedding lattice (closest
  vector) to make |2 - eps pi_J| small at every embedding. Test N(2 - eps pi) = +-9721.
- The level transport: an A_3 point of 1620 (coset enumeration at v = 3 for 9719, 9721, S157 method), lifted to A_4 by
  LEQ with sigma a non-unit.
- EW3 for 675, 1620, 2322, 2727, 2943, 3483, 3510 beyond six terms.
- The triple-product family s_(3^(v-1)) s_b c_c: why the 3-power sine appears at v = 2 and 3.

## 10. Files

The scripts and outputs listed in section 3. No kernel file.
## 11. Record (S159)

The manager checked the level-3 window forms independently with an own script (80 digits over the 27 embeddings of
K_3, c_0 = 2):
- 378 gives -2267, 2269;
- 432 gives -2591, 2593;
- 1188 gives -7127, 7129;
- 1755 gives -10529, 10531;
- the shortest forms of 135 and 837 give -809, 811 and -5021, 5023.

Each has D = 2, members exactly 6y -+ 1, both prime. The manager also recomputed the mean-log caps 2 log F_v / 3^v:
1.889, 0.882, 0.376, 0.153 at v = 1 .. 4.

Not checked by the manager: the six-term meet-in-the-middle searches, the level-4 searches (81 cosets, 2391688
halves), the product scans, and the text changes in STATE.md, TREE.md, unstick_S.md section 31 and
line_S_construction.md.