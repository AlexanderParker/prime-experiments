# Session 157, line S: EW => at level 3 for 809, 811 by lattice enumeration

Child of S156 (`session156.md`; `unstick_S.md` section 29). Date: 2026-12-15.

Record point: `session156.md` section 11 now records the manager's independent check of LTW at w = 1, 2, 3, and what the
manager did not check.

Notation. K_v = Q(theta_v), n = 3^v, O_v = Z[theta_v] with the c-basis c_k = 2cos(2 pi k j/3^(v+1)) at the embedding j;
T2(x) = sum of x_j^2 over the n real embeddings. A window point of A_3 for the pair (809, 811) is Z in O_3 with
N(1 - Z) = +-809, N(1 + Z) = +-811 (Z -> -Z swaps the two members, so one orientation covers both).

## 1. The search in its own coordinate (written before computing)

**1.1 The coset.** Put pi = 1 - Z. Then |N(pi)| = 809 and |N(2 - pi)| = 811 say: pi generates a prime P above 809,
2 - pi generates a prime Q above 811, and pi = 2 mod Q. Both primes split completely in K_3 (809 = -1, 811 = 1 mod 81),
so P = (809, theta - r) and Q = (811, theta - s) with r, s roots of the minimal polynomial of theta_3 mod 809 and mod 811.
In coordinates a (the c-basis), pi = sum a_k c_k lies in

  C(P, Q) = {a : sum a_k c_k(r) = 0 mod 809,  sum a_k c_k(s) = 2 mod 811},

a coset of the lattice PQ (two congruences, index 809 * 811 in O_3). The Galois group (cyclic of order 27) acts freely
on the pairs (P, Q), so P is fixed (one orbit) and Q runs over the 27 primes above 811: 27 cosets.

**1.2 The size function and the enumeration.** T2(pi) = |E a|^2, E the embedding matrix: the search is a
closest-vector enumeration in the 27-dimensional lattice PQ (embedded by E, LLL-reduced) around the coset
representative, complete up to a bound T2(pi) <= B: every pi in C(P, Q) with T2(pi) <= B is listed, and the norm
conditions are tested on each. AM-GM gives T2(pi) >= n |N(pi)|^(2/n) = 44.34 for 809 at n = 27 (25.42 for 107, 31.20 for
269 at n = 9). The enumeration covers the part of the solution set with T2 <= B; window points of larger T2 are not
covered (T2 is not bounded on A_3 by the members: one embedding can be large while others sit near +-1).

**1.3 Principality.** If no element of norm +-809 is found, P may be non-principal; a found generator settles P. The
class number of K_3 = Q(zeta_81)^+ is not used here; the search lists generators it finds.

**1.4 Separate floors.** For item 4: the generators of P (|N(pi)| = 809, pi in P, no condition at Q) and the elements of
the coset 2 + Q with |N(2 - pi)| = 811, each enumerated by T2 in its own lattice (index 809, resp. 811), with the lowest
T2 reached.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LGATE | at v = 2 the enumeration of C(P, Q) for (107, 109) and (269, 271) finds points of A_2, and the smallest T2 found equals the smallest T2 over the rows of `session152a_pts2.txt` (63 for 18, 144 for 45) | no | a smaller T2 than the rows give, or no point found up to the bound |
| **EW3 (the law)** | EW => at v = 3 for (809, 811): there is Z in O_3 with N(1 - Z) = +-809 and N(1 + Z) = +-811 | no (K109 is the converse direction) | none by a finite search; the enumeration up to B proves "no window point with T2(1 - Z) <= B" |
| EW3-B | such a Z exists with T2(1 - Z) <= B (B the bound reached, stated after the gate) | no | the complete enumeration up to B with no point |
| UCN-3 | a found point lies on a UCN lift: its sigma = N_(3/2)-part is a unit of norm 1 and delta/sigma is an A_2 point of 135 | no | a found point with sigma not a unit |

Predictions: LGATE holds (the method is complete up to B). EW3-B holds: I predict a window point of A_3 for (809, 811)
within the reachable bound, since at v = 2 the window points are among the shortest vectors of their cosets (to be
read in the gate). If found, UCN-3: the point is not a lift with sigma = 1 (S156 found none in its boxes), and its sigma
is read as it comes.

Child if a point is found: the same enumeration for 270, 378, 432 at the same bound, and the point's sigma and w. Child
if none: the floors of 1.4 and the gap between them.

**Scorecard:** section 4.

Bound, fixed after the gate and before the level-3 pair runs: B = 300 at level 3 (one run of the P-lattice at B = 150
for the cost, 2 s; the pair run at B = 300 costs about 2 minutes per pair of primes over the 27 cosets), and the same
B for 270, 378, 432.

## 3. Results

Scripts: `session157a.py` (the coset enumeration; arguments v p p' B mode), `session157b.py` (the UCN reading of a
point). Outputs: `session157a_pair_v2_107_109_B70.txt`, `session157a_pair_v2_107_109_B200.txt`,
`session157a_pair_v2_269_271_B250.txt`, `session157a_genP_v3_809_811_B150.txt`, `session157a_pair_v3_809_811_B300.txt`,
`session157a_pair_v3_1619_1621_B300.txt`, `session157a_pair_v3_2267_2269_B300.txt`,
`session157a_pair_v3_2591_2593_B300.txt`, `session157b_out.txt`. Every coset table is printed in full in its file.

**3.1 Gate at level 2 (LGATE).**

| pair | B | cosets | lattice points | window points found | smallest T2 of a window point | smallest T2 over the rows of session152a_pts2.txt | rows in P with T2 <= B found |
|---|---|---|---|---|---|---|---|
| 107, 109 | 70 | 9 | 2 | 1 | 63 | 63 | (all) |
| 107, 109 | 200 | 9 | 329 | 20 | 63 | 63 | 40 of 40 |
| 269, 271 | 250 | 9 | 143 | 7 | 144 | 144 | 14 of 14 |

Every window point found is a row of the S152 file, and every row whose 1 - Z lies in P with T2 <= B is found (the row
file lists each point in both orientations, hence 40 rows for 20 points). The smallest window point at T2 = 63 for
(107, 109) is Z = (2, 0, 0, 0, 1, 1, -1, 0, 1). LGATE holds.

**3.2 P is principal.** The P-lattice (index 809) up to T2 = 150 holds 9 points, two of them generators: 1 - Z with
Z = (2, 0, ..., c_6: 1, c_13: 1, c_21: 1, ...) of norm 809 at T2 = 135, and its partner of norm -809. The primes Q above
811 are principal too: the elements with |N(2 - pi)| = 811 in the tables generate their Q (21 of 27 cosets carry one), and
the Galois group permutes the 27 primes transitively. No class-number theorem is used.

**3.3 The test at level 3, B = 300, all 27 cosets per pair.**

| column | pair | lattice points with T2 <= 300 | min T2 in the cosets | min T2 of an element with |N(pi)| = p (cosets) | min T2 with |N(2 - pi)| = p' (cosets) | window points |
|---|---|---|---|---|---|---|
| 135 | 809, 811 | 1298 | 162 | 162 (26) | 216 (21) | **1** (coset theta = 37 mod 811, T2 = 243) |
| 270 | 1619, 1621 | 331 | 162 | 243 (17) | 162 (11) | **1** (coset theta = 411 mod 1621, T2 = 243) |
| 378 | 2267, 2269 | 195 | 189 | 216 (14) | 189 (7) | 0 |
| 432 | 2591, 2593 | 129 | 216 | 216 (14) | 243 (9) | 0 |

The two window points, with members by exact degree-27 norms (resultant with T^3(x) + 1):

| column | Z (c-basis of K_3, c_0 .. c_26) | N(1 - Z) | N(1 + Z) |
|---|---|---|---|
| 135 | (0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0) | -809 | 811 |
| 270 | (0, 1, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1) | -1619 | 1621 |

**A_3 has window points: 809, 811 and 1619, 1621 are window points of A_3.** Both are vectors of six entries +-1,
with T2(1 - Z) = 243 = 9 * 27 (at level 2 the smallest is 63 = 7 * 9). With c_k + c_(27-k) = -c_(27+k) (3 not dividing
k) and c_a - c_b = s_((a+b)/2) s_((a-b)/2), s_k = zeta_81^k - zeta_81^-k:
Z_135 = c_13 - c_11 + c_34 - c_30 = s_12 s_1 + s_32 s_2, and Z_270 = c_2 + c_46 - c_16 - c_28 = s_9 (s_37 - s_7).

**3.4 The UCN reading (session157b).** sigma = (N_rel(1 - Z) + N_rel(1 + Z))/2, delta = (N_rel(1 + Z) - N_rel(1 - Z))/2,
relative norms to K_2 computed exactly in the c-basis of K_2.

| column | z (K_2 part) | N_rel(1 - Z) | N_rel(1 + Z) | sigma | N_2(sigma) | delta | N_2(delta) |
|---|---|---|---|---|---|---|---|
| 135 | (0, 1, 0, 0, 0, 0, 0, 0, 1) | (-11, 6, 5, -14, -2, 7, -9, -5, 12), norm -809 | (7, -6, -5, 8, 2, -7, 3, 5, -6), norm 811 | (-2, 0, 0, -3, 0, 0, -3, 0, 3) | -220427 = -53 * 4159 | (9, -6, -5, 11, 2, -7, 6, 5, -9) | -712479 = -3 * 53 * 4481 |
| 270 | 0 | (-11, -5, 1, 0, 6, 6, 6, 8, -1), norm -1619 | (-11, -7, 5, 0, -12, -6, 6, -2, -11), norm 1621 | (-11, -6, 3, 0, -3, 0, 6, 3, -6) | 82513 = 109 * 757 | (0, -1, 2, 0, -9, -6, 0, -5, -5) | 729 = 3^6 |

Neither sigma is a unit. Both are 1 mod 3, as RN requires (sigma = 1 + 3(z^2 - N(g))). **Neither point lies on a UCN
lift**: UCN needs sigma a unit, and then w = delta/sigma; here it is not. Both
are points of the homogeneous form H_2(sigma, delta) = N_2(sigma - delta) + N_2(sigma + delta) = 2 with sigma not a unit.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| LGATE | complete up to B; smallest T2 63 and 144 | 63 and 144; 40 of 40 and 14 of 14 rows found | holds |
| EW3 (135) | a window point of A_3 for 809, 811 exists | Z_135, exact norms -809, 811 | PROVED (instance Z_135; exact degree-27 norms) |
| EW3-B | within T2 <= 300 | T2 = 243 | holds |
| EW3 (270) | (child) a window point for 1619, 1621 | Z_270, exact norms -1619, 1621 | PROVED (instance Z_270) |
| EW3 (378, 432) | (child) within T2 <= 300 | none in T2 <= 300 | OPEN (box T2 <= 300, all 27 cosets) |
| UCN-3 | a found point lies on a UCN lift (sigma a unit) | N_2(sigma) = -53 * 4159 and 109 * 757 | FALSE AS STATED (instances Z_135, Z_270) |

My prediction "not a lift with sigma = 1" held, and the found points are further from the lift than predicted: sigma is
not a unit at all.

## 5. Mechanism

The search coordinate is the pair of primes: Z is a window point exactly when 1 - Z generates a prime P above p and
1 + Z = 2 - (1 - Z) generates a prime Q above p' = p + 2, so 1 - Z lies in the coset {pi in P : pi = 2 mod Q} of PQ.
Both primes split completely in K_v because 6y -+ 1 = -+1 mod 3^(v+1) at level >= v; the coset is then a lattice coset
of index p p' and the two norm conditions are tested on its short vectors. At level 3 the coset minimum is about 160 to
220 and the window points sit just above it (T2 = 243), as at level 2 (63 at the floor of the coset tables, 54 to 99).

The relative norm sends every point of A_3 to a point (sigma, delta) of H_2 with the same members (N_3 = N_2 o N_rel), and
sigma = 1 + 3(z^2 - N(g)) = 1 mod 3. UCN covers exactly the fibre over sigma a unit. The window points of the two
columns found sit over sigma of norm 53 * 4159 and 109 * 757, outside that fibre: this is why S156's unit-sigma boxes
found no lift. The A_2 points are the sigma = 1 slice of H_2; A_3 lands in all of H_2.

Prior art: the method is the standard search for elements of given norm by lattice reduction in an ideal (Fincke-Pohst
enumeration on an LLL-reduced basis).

## 6. Counterpoints and adjudications

- **UCN-3 (refuted).** Counterpoint: the found Z may still be a UCN lift of some other A_2 point after a Galois or
  unit change of coordinates (Z -> eps Z is not allowed, but the split Z = z + gamma depends only on Z). sigma is
  determined by Z through the relative norms, and its norm is Galois-invariant: N_2(sigma) = -53 * 4159 is not +-1 in any
  coordinate. Adjudication: FALSE AS STATED for Z_135 and Z_270. UCN keeps its proof; it covers the unit fibre only.
- **EW3 for 378, 432 (none in the box).** Counterpoint: the coset minima rise with p p' (189 and 216 against 162), so
  T2 <= 300 is a thinner part of the coset for the larger pairs; the two found points sit at 243, 81 below the bound.
  Adjudication: OPEN; the box says nothing about T2 > 300.
- **EW3 by instance.** Counterpoint: an instance at one pair is a check, not a law for every pair of level >= 3.
  Adjudication: the statement EW3 is an existence statement for the named pair, and the instance proves it; EW => at
  v = 3 for all window twins of level >= 3 stays OPEN.

## 7. What it gives

- EW => at v = 3 has its first instances: the window twins 809, 811 and 1619, 1621 are window points of A_3. With K109
  (a window point of A_v is a twin of level >= v), A_v now has window points at v = 1, 2, 3.
- The converging statement (window points of A_v at unboundedly many v) needs a construction that passes from level to
  level. UCN with sigma a unit is not that construction for these points; the passage goes through H_2 with sigma a
  non-unit of norm 1 mod 3. The tower LTW is a construction from level to level, but its points lie beyond the window.
- K50-K109 decide none of this session's statements.
- Filter verdict: the window side at level 3 is settled for two columns; the level-to-level construction is OPEN.
  Verdict: OPEN.

## 8. Laws

- LGATE: the coset enumeration is complete up to its bound (checked against the S152 rows at v = 2).
- EW3 (135, 270): PROVED by the instances Z_135, Z_270 (exact norms).
- LHN (identity): for Z in O_v, with sigma, delta from the relative norms, N_v(1 -+ Z) = N_(v-1)(sigma -+ delta); so
  Z in A_v iff (sigma, delta) in H_(v-1), members kept; sigma = 1 mod 3 (RN). PROVED (transitivity of the norm).
- UCN-3: FALSE AS STATED (Z_135, Z_270).
- EW3 (378, 432): OPEN, none with T2 <= 300.

## 9. Open items

- **Next test.** The H_2 fibre of the window: for 135, the points (sigma, delta) of H_2 with members -809, 811 and
  sigma = 1 mod 3, and whether each lifts to A_3 through the lift equation LEQ with sigma a non-unit (S156 section 1.1
  without the unit condition). Statement: every H_2 point of 135 with sigma = 1 mod 3 of small norm lifts.
- The six-term +-1 form of both points (T2 = 9 * 27; Z_135 = s_12 s_1 + s_32 s_2, Z_270 = s_9(s_37 - s_7)): whether
  the window points of level >= v at level v are short sums of products s_a s_b, and which.
- EW3 for 378 and 432 above T2 = 300.
- EW => at v = 3 for all 14 window twins of level >= 3. OPEN.

## 10. Files

`session157a.py`, `session157b.py` and the outputs listed in section 3. No kernel file.
## 11. Record (S158)

The manager checked both level-3 points independently with an own exact script (27 x 27 integer determinants over
O_3 = Z[theta_3], minimal polynomial T^3(x) + 1, c-basis c_0 .. c_26): Z_135 gives N(1 - Z) = -809, N(1 + Z) = 811;
Z_270 gives -1619, 1621; D = 2, all four members prime, T2(1 - Z) = 243 for both. The sine forms s_12 s_1 + s_32 s_2
and s_9(s_37 - s_7) agree with Z at all 27 embeddings to 10^-58.
The manager's short-form scan (every four-term form c_i + c_j - c_k - c_l in the full cosine index set, c_0 = 2,
numpy then 80 digits) gives window points of this form: v = 1, c_0 + c_1 - c_2 - c_4 (19, -17; y = 3); v = 2,
c_0 + c_1 - c_5 - c_6 (-107, 109; y = 18); v = 3, c_1 + c_2 - c_17 - c_39 (809, 811; y = 135), c_1 + c_7 - c_17 - c_25
(1619, 1621; y = 270) and c_1 + c_9 - c_12 - c_38 (5023, -5021; y = 837, a level-3 window column this session did
not search); v = 4, none (every index set up to 121).
Not checked by the manager: the completeness of the coset enumeration, the minima for 378 and 432, the level-2 gate
files, and the text changes in STATE.md, TREE.md, unstick_S.md section 30 and line_S_construction.md.