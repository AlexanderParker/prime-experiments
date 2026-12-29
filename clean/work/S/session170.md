# Session 170: what tells a prime member from a two-prime tooth member

Child of S169 (`session169.md`). Brief of 2026-12-23: test every object on the record that is computed from a column
for whether it tells a prime member from a two-prime tooth member, on the 19 columns of S169 section 2.3 (16 twin, 3
tooth) and on a hold-out (own level L = 2, 3; both members below F_L^3; both all-deep at L). Make the first object that
separates and passes its goal test the next statement; if none passes, say so and name the shadow. Labels: PROVED
(kernel or written proof), WRITTEN, COMPUTED, MEASURED, HEURISTIC.

Scripts: `session170a.py` (record point 3, gate, square condition, every object on the core and the hold-out;
`session170a_out.txt`), `session170b.py` (goal tests at L = 1..5; `session170b_out.txt`), `session170c.py`
(mechanism checks on the hold-out tooth members; `session170c_out.txt`). Kernel: `proofs/LineSK112GearMirror.lean`
(K112), audit `session170_axioms.txt`.

## 0. Findings first

- **Separation.** Two objects separate the core and the hold-out with 0 exceptions both ways: the square condition
  (the reference row; it is the factorization) and line Y's certificate CK through the factored index 6y (it is a
  primality proof). Both are SIGHTED by construction. Every other object is PARTIAL or BLIND:
  - root counts, edge-residue counts and the DTA base-class count see the number of distinct prime factors, not the
    number of prime factors: they miss exactly the square teeth p^2 (11448 at L = 2; 657720, 1682208, 2621160, 3179088
    at L = 3) [PROVED: the count is 3^(L omega(m)); COMPUTED];
  - CK with fixed witnesses misses 4 teeth (5778, 422658, 839160, 3865320): depth puts N_L inside the group order of
    each factor and inside 6y, so the witness passes whenever its order sits in that common part;
  - digit parity B in base N_L is +1 at a tooth member exactly when both factors are = +1 mod N_L (the carry-free
    product) [PROVED; 57 of 57 hold-out tooth members]: it misses 13 of 19 teeth at L = 2 and 21 of 36 at L = 3; in base 6
    it misses 17 of 19 and 33 of 36;
  - the strips: every tooth lies in a strip (0 exceptions, `tooth_strip`), but 93 of 124 band twin columns at L = 2 and
    485 of 696 at L = 3 lie in strips too;
  - BLIND: depth, alignment, the mirror, the DTA base's existence, the towers, the points of A_v, the unit index (index
    1 at all 57 hold-out tooth members for every Galois twist, and index 2 at the twin member 106541), sizes in the band.
- **Where the separation lives (K112, PROVED in the kernel).** A gear a N + e (e = +-1) strikes the member N w + s exactly
  at w = s e a mod (a N + e): the offsets +-a from the origin 0, the right member and its mirror, a being the gear's own
  column index (`gear_strike`). A composite all-deep member below F^3 is struck by such a gear (`band_gear_P`,
  `band_gear_M`), and the smaller one has a <= A_L ~ sqrt(N_L). So on the aligned set of the band the only rows that
  tell a tooth from a twin are the tooth gears G_L = {a N +- 1 prime, a <= A_L}: 4, 7, 11, 14, 21 gears at L = 1..5. In
  the owner's terms: the band's teeth are the walks w = +-a + k (a N +- 1) launched from the window's own columns a and
  their mirrors -a, stepping by the column's own members.
- **Blind by class (PROVED).** Any object whose value at a column is a function of depth at L and of the strikes of
  gears below F_L or non-deep gears is constant on the test set, so it cannot separate. Depth, alignment, the mirror,
  the aligned set and every sieve of the non-deep gears are in this class. Depth read at any other level is blind too:
  both members are deep below L and neither above.
- **The tooth side converges.** The strike mass of the tooth gears, M_L = sum over G_L of 2/d, is at most
  4(1 + ln A_L)/(N_L - 1) [PROVED], so sum over L of M_L is finite: 0.315, 0.107, 0.033, 0.0115, 0.0039 at L = 1..5.
  The tooth share of the own-level aligned band columns follows it: 0.323, 0.133, 0.049, 0.016, 0.0055, that is about
  1.3 * 3^-L [MEASURED, L = 1..5: 10 of 31, 19 of 143, 36 of 732, 64 of 3969, 143 of 26195].
- **Goal tests.** Every SIGHTED object decides a given column and produces none (0 columns produced; line Y's CK is the
  precedent). None passes. What the sighted objects have in common: each reads the strikes of the tooth gears G_L, that
  is, the factorization of the member, from the member given. What every producer on the record shares: it supplies
  depth, which a tooth has too (5778 = T^2(3) is a tower point and a tooth column).
- **The next statement** reads the one object that sights by position: the zones between the strips, where no tooth
  can sit (K110 `tooth_strip`, `zone_twin`). In a zone the second member's primality is its depth, so a blind producer
  suffices there. Next: ZAL at the own level, by segment, at L = 3, 4, 5 (section 7), pre-registered, not run.

## 1. Record points (the manager's check of S169, applied)

1. The manager's independent check, and what was not checked, is recorded in `session169.md` section 11 (new): S169
   committed and pushed (19cdbca); no kernel file, no rebuild, no audit; DTA, OLD, MIR read from the kernel names, DGB
   read (Bauer); least bases 29, 168, 97165, 85438609, 8063391322 with root counts 3, 9, 9, 9, 81; FBD 38, 188, 1043,
   5960, 39028 and 15, 3, 1, 0, 0 against 12.47, 3.50, 0.71, 0.05, 0.03; the unit index at the six OLE columns and at
   L = 1, 2. Not checked: the cone counts in my coordinates, the model sums beyond the two limits, the scripts line by
   line, DGB beyond reading.
2. The prime members of the six OLE columns are eleven, not ten; corrected in `session169.md` (sections 0, 7.3, 9),
   `unstick_S.md` section 44, `STATE.md`, `TREE.md`, `line_S_construction.md`. The row of `session169c_out.txt` that
   gave the composite 1259387 = 971 * 1297 an index is struck.
3. The one-divisibility table of S169 section 5.1 compared columns with an event (242, 175, 110, 58, 46) against
   expected events. My event counts [`session170a.py` part 0, COMPUTED] are 270, 183, 112, 58, 46, equal to the
   manager's; the columns with two events are 28, 8, 2, 0, 0, and none has three. Corrected in `session169.md` 5.1. The
   reading does not change: the events track the expectation (268.2, 173.8, 116.5, 55.4, 52.1).
4. `session169.md` line 116: "18 columns" corrected to 19 (8 + 5 + 5 + 1).
5. 42-ii and 41-i are recorded as run (COMPUTED by the manager) in `session169.md` section 11 and struck from the
   never-run list (`session169.md` section 4, `unstick_S.md` sections 44 and 45). 42-ii: the least K108 base sits where
   a random residue would (r = n 9^v/(36y^2 - 1) against Exp(1), Kolmogorov distance 0.067, 0.021, 0.011 at v = 2, 3, 4
   against 5% lines 0.099, 0.042, 0.018). 41-i: 875 fixed cyclotomic shapes; no point of A_v at v = 3, 4, 5; the slowest
   growth 0.340 per conjugate against the band's 0.229 at v = 4 and 0.090 at v = 5.
6. OLE2 stays OPEN with its test not run. In this session it enters only as one row of the table (its equation in prime
   generators).

## 2. Gate (`session170a.py` parts 1 to 3)

### 2.1 The hold-out counts [COMPUTED, factored completely by a sieve to F_3^3, no cap]

| L | N | F^2 | F^3 | columns | twin | tooth | window (teeth there) | band |
|---|---|---|---|---|---|---|---|---|
| 2 | 54 | 2809 | 148877 | 147 | 128 | 19 | 4 (0) | 143 |
| 3 | 162 | 25921 | 4173281 | 744 | 708 | 36 | 12 (0) | 732 |

- The manager's counts are reproduced: 147 (128, 19) and 744 (708, 36). The L = 2 tooth list is identical to the
  manager's 19 (5778, 8640, 11448, 17442, 29538, 40122, 44172, 45738, 51462, 68742, 86562, 88182, 88398, 96660, 100170,
  105840, 137322, 141372, 145530).
- Two L = 2 columns have both members teeth: 88182 (88181 = 109 * 809, 88183 = 163 * 541) and 105840 (105839 = 109 * 971,
  105841 = 53 * 1997). So the hold-out has 21 tooth members at L = 2 and 36 at L = 3.
- Square teeth: 11449 = 107^2 (L = 2); 657721 = 811^2, 1682209 = 1297^2, 2621161 = 1619^2, 3179089 = 1783^2 (L = 3).
- The 36 tooth columns at L = 3 with their factors are listed in `session170a_out.txt` part 1.
- Window check: every all-deep window column is a twin column (4 at L = 2, 12 at L = 3), as `deep_window_twin` (K109)
  forces (a two-prime tooth is at least F^2).
- The core set: the 19 columns have own level L, both members below F^3, both all-deep at L: 16 twin, 3 tooth, 6 in the
  window [COMPUTED, `session170a_out.txt` part 2].

### 2.2 The square condition [COMPUTED; prior art: Brillhart-Lehmer-Selfridge 1975, Theorem 5]

Member m = N^2 o + N f + s, s = +-1; standard digits 0 <= f < N and the signed form (o + 1, f - N). The condition: in one
form o >= 1 and f^2 - 4o (s = +1) or f^2 + 4o (s = -1) is a square r^2 giving a, b >= 1 with ab = o; then
m = (aN + e)(bN + e) (s = +1, e the sign of f) or (aN + 1)(bN - 1) (s = -1, f = b - a). Every factorization found is
checked by multiplication.

| set | prime members, condition holds | tooth members, condition holds |
|---|---|---|
| core | 0 of 35 | 3 of 3 |
| hold-out L = 2 | 0 of 273 | 21 of 21 |
| hold-out L = 3 | 0 of 1452 | 36 of 36 |

- The three core tooth members carry the signed form: 5777 (o = 2, f = -1: 53 * 109), 17441 (o = 6, f = -1:
  107 * 163), 1259387 (o = 48, f = -2: 971 * 1297). The manager's check is reproduced, 0 exceptions.
- It is SIGHTED by construction [PROVED]: the condition holds iff the member is a product (aN + e1)(bN + e2) with
  a, b >= 1, and below F^3 an all-deep composite member is exactly such a product (`deep_two`, `toothP_of_deep`,
  `toothM_of_deep`, K110). It is the reference row of the table.

## 3. The table of objects

Each rule was written from the definition before computing; "says twin" is the rule's verdict on a column. Exceptions are
counted on band columns (the window holds no tooth). Core: 16 twin, 3 tooth. Hold-out band: L = 2, 124 twin and 19 tooth
columns; L = 3, 696 and 36. [COMPUTED, `session170a_out.txt` part 4, unless marked.]

| # | object | definition | where proved | rule, pre-registered | core | hold-out | verdict |
|---|---|---|---|---|---|---|---|
| R0 | square condition | f^2 -+ 4o a square in one digit form, with ab = o | K110 teeth; BLS | twin iff it holds at neither member | 0 exc. | 0 exc. (L = 2, 3) | SIGHTED (reference) |
| 1 | depth at L | every prime factor = +-1 mod 3^(L+1) | K89 | none: holds on every column of the test set | constant | constant | BLIND, PROVED (4.1) |
| 2 | alignment | a base with both members on its legs | K94 `aligned_iff_deep` | none: aligned iff deep | constant | constant | BLIND, PROVED (4.1) |
| 3 | the mirror (MIR) | right-deep set = left-deep set reflected | `deep_natAbs` | none: a function of depth | constant | constant | BLIND, PROVED (4.1) |
| 4 | DTA base, existence | n with (36y^2 - 1) mid T^L(6n) - 6y | K94, K108, `iter_modEq` (S169) | none: exists for every aligned column (C38) | constant | constant | BLIND, PROVED |
| 5 | DTA base classes mod 36y^2 - 1 | number of n mod pq with the double tooth | S169 2.1; 4.2 here | twin iff 9^L classes | 0 exc. | 1 exc. (11448); 4 exc. (657720, 1682208, 2621160, 3179088) | PARTIAL: sees omega, not Omega (4.2) |
| 6 | root count | roots of T^L(x) = 1 mod 6y - 1 and of T^L(x) = -1 mod 6y + 1 | `deep_root`; 4.2 here | twin iff 3^L roots at each member | 0 exc. | same 1 and 4 square teeth | PARTIAL (4.2) |
| 7 | edges (K68, K81): edge residues | x mod m with m a row of x at a level 1..L | `succEdge`, `power_duality`, S120 count | twin iff 3^(L+1) - 3 edge residues at each member | 0 exc. | same 1 and 4 | PARTIAL (4.2) |
| 7' | the edge and the duality themselves | a larger twin base n'; the c-th power condition in the group of order q -+ 1 | K68, K81 | none: an edge is defined from a twin base, the duality from a prime member | - | - | no rule: the object takes the twin column as input |
| 8 | least DTA base, cofactor j | the least n of row 5; j = (T^L(6n) - 6y)/pq | K108 | none from the definition | r: twin median 0.745 / 0.705, tooth 0.065 / 0.026 (L = 2 / 3) | tooth r above the least twin r: 54 of 55 | no rule; what is missing: a law that turns the class count into a size of the least class |
| 9 | the slot (K82); the mirror slot's step targets (K77) | the other member as the slot of a leg; `mirror_prime_steps` | K77, K82 | prime iff the only step targets of x are 0 and -x | by construction | by construction | SIGHTED by construction (the step targets are the divisors); decides only |
| 10 | FBD at a column | double-tooth bases among n <= B | S169 5.1 | as row 5 (B times the class count over pq) | as row 5 | as row 5 | PARTIAL (row 5) |
| 11 | towers (K89, K111) | 6y = T^d(X), S^d(m) | `tower_deep`, `band_tower` | none: a tower supplies depth only | tower columns 5778 = T^2(3), 17442 = S^2(2), 1259388 = T(108) are tooth columns | - | BLIND, COMPUTED (instances) |
| 12 | points of A_v, N(1 -+ Z) | both members norms of one element | S150-S165; K89 | none: norms multiply | all 19 core columns are A_1 points, 3 of them tooth columns; 5778 is an A_2 point (the tower) | - | BLIND, COMPUTED (instances) |
| 13 | unit index at a member | [F_m* : image of -1 and the cyclotomic units]; at a tooth, [(Z/m)* : image], every relative Galois twist | S169 7.3 | twin iff index 1 at both members | 3 exc. (every tooth) | 1 twin exc. (106542), 19 + 36 tooth exc. | BLIND on the teeth, COMPUTED (index 1 at all 57 tooth members, every twist) |
| 14 | the two-unit equation of OLE2 | u pi + u' rho = 2 | S162 (LINK) | (a) any generators: none; (b) pi, rho prime elements: twin iff solvable | (a) 5778 is an A_2 point with N(1 - Z) = 5777 | not computed (OLE2 not run) | (a) BLIND, COMPUTED (instance); (b) SIGHTED by definition: primality is its input |
| 15 | CK, the certificate through 6y | Pocklington N - 1 for 6y + 1, Morrison N + 1 for 6y - 1, with 6y factored | line Y S45 | twin iff both certified | 0 exc. | 0 exc. | SIGHTED by construction |
| 16 | CK with fixed witnesses | 2^(6y) = 1 mod 6y + 1; U_(6y)(P, Q) = 0 mod 6y - 1 (line Y's pair) | line Y S45 addendum | twin iff both pass | 1 exc. (5778) | 1 exc. (5778); 3 exc. (422658, 839160, 3865320) | PARTIAL (4.4) |
| 17 | digit parity B, base N_L | (-1)^(number of factors of the digit polynomial over Z) | line Y S43 (Cohn, BFO) | twin iff B = -1 at both members | 3 exc. (all teeth) | 13 of 19; 21 of 36 | PARTIAL: sees the (+1, +1) teeth only (4.3) |
| 17' | digit parity B, base 6 | as 17 in base 6 (line Y's base) | line Y S43 | as 17 | 2 exc. (5778, 17442) | 17 of 19; 33 of 36 | PARTIAL |
| 18 | strips (`tooth_strip`, `zone_twin`) | w within o + 1 of an origin o N | K110 | twin iff w lies in no strip | 6 twin exc. | 93 of 124 twin; 485 of 696 twin; 0 tooth exc. | PARTIAL, exact on the tooth side |
| 19 | sizes (WCV) | the members' size | K109 window | twin iff both members below F^2 | window: 0 exc. | window 4 + 12 twin, 0 teeth; band: twin 2970..146988 and tooth 5778..145530 (L = 2), twin 26892..4157892 and tooth 79380..4088880 (L = 3) | SIGHTED in the window (P1, K109); BLIND in the band (overlap) |
| 20 | the tooth gears at the mirror offsets (K112) | some a N + e, a <= A_L, divides a member: w = s e a mod (a N + e) | K112 (this session) | twin iff no gear of G_L strikes | 0 exc. | 0 exc.; the offset law holds on all 11, 21, 36, 64, 143 tooth members at L = 1..5 | SIGHTED by construction (row R0 read as strikes) |

Rows not computed separately are SIGHTED or BLIND by their definition, as stated. The core table with every value is
in `session170a_out.txt`; the hold-out table, one row per column, follows it.

## 4. Blindness and sighting by class

### 4.1 Class S: depth and the gears that do not strike (PROVED)

Hypothesis: an object Phi whose value at a column y = 3^L w is a function of (i) the depth signs of the members at L and
(ii) which gears g divide which member, for g < F_L or g not deep at L.

Proof. On the test set both members are all-deep at L: every prime factor is >= F_L and = +-1 mod 3^(L+1). So no gear
below F_L and no non-deep gear divides either member, and the data (i), (ii) are the same at every column. Phi is
constant there and cannot separate.

Members of the class: depth at L, alignment (K94), the mirror (MIR), the aligned set and its counts (zone counts, ZAL's
segments), the existence of the DTA base (C38), the depth that the towers supply (`tower_deep`), every sieve of the
non-deep gears.

Depth read at another level is blind too [PROVED]: for v_3(y) = L the members are = -+1 mod 2 * 3^(L+1) and not = +-1
mod 3^(L+2). At L' <= L every prime factor of either member is = +-1 mod 3^(L'+1), so both kinds are deep. At L' > L a
prime member is not = +-1 mod 3^(L'+1); a tooth member whose two factors were both = +-1 mod 3^(L'+1) would be too, so
neither kind is deep.

### 4.2 Class O: counts multiplicative over the distinct prime factors (PROVED, written)

For an all-deep member m and k <= L, the number of x mod m with T^k(x) = +-1 is 3^(k omega(m)), where omega counts the
distinct prime factors.
- At a prime p = +-1 mod 3^(k+1) the roots of T^k(x) = -1 are t^j + t^-j for t of order 3^(k+1) and 3 not dividing j:
  3^k of them, in F_p or in the norm-one torus of F_(p^2).
- They are simple: T^k(x) = -1 has derivative product 3^k prod (T^i(x)^2 - 1), and T^i(x) != +-1 at these roots.
- So Hensel lifts them uniquely to p^2, and CRT multiplies over the distinct primes.
- The roots of T^k(x) = +1 are their negatives (T is odd).

So the root count (row 6), the edge residues (sum over k of 2 * 3^(k omega)), and the DTA base classes (row 5: the
product of the two members' counts) are 3^L, 3^(L+1) - 3, 9^L at a twin column, 9^L, (9^(L+1) - 9)/4, 27^L at a tooth
column with two distinct factors, and the twin values at a square tooth p^2.
- Constructed root by root and checked [COMPUTED]: every root verified; at L = 2 every member checked against direct
  evaluation over all x mod m, 310 members, 0 mismatches.
- This class sees omega, not Omega: PARTIAL, missing exactly the square teeth (1 at L = 2, 4 at L = 3).

### 4.3 Digit parity B in base N_L (PROVED, written; COMPUTED 57 of 57)

B(m) = +1 at a band tooth member iff both factors are = +1 mod N_L.
- If m = (aN + 1)(bN + 1), then ab < N - 3 and a + b < N below F^3, so the digits are (ab, a + b, 1) and the digit
  polynomial is (aX + 1)(bX + 1): two factors, B = +1.
- Otherwise the digit polynomial is irreducible.
  - For s = +1 its constant digit is 1; a factorization (alpha X + 1)(beta X + 1) with positive middle digit gives
    m = (alpha N + 1)(beta N + 1), and unique factorization of the two-prime tooth makes these the factors.
  - For s = -1 the constant digit is N - 1 and the middle digit is below N. A factorization (alpha X + beta)(gamma X + delta)
    with beta delta = N - 1 would give m two factors not = +-1 mod N (or alpha = 1, gamma = 0). That is impossible for a
    product of two primes = +-1 mod N.
- At every prime member B = -1 (Cohn, Brillhart-Filaseta-Odlyzko).
- B in base N_L is the standard-form square condition for s = +1 only; the signed form and s = -1 are the carries
  that line Y's B misses (S43: "the carries are the whole difference between B and lambda").

### 4.4 Fixed witnesses (WRITTEN; `session170c_out.txt`)

At a tooth member p1 p2 the base-2 test (s = +1) passes iff ord_(p_i)(2) divides 6y at both factors. Line Y's Lucas test
(s = -1) passes iff the rank of p_i divides 6y at both factors.
- Depth makes this likely. For p_i = a_i N + e_i the group order (p_i - 1, or p_i - (D | p_i)) is divisible by N when its
  sign matches, and N divides 6y.
- So gcd(group order, 6y) contains N and is often large: 54, 108, 162, 648 in the hold-out. The test passes when the
  witness's order falls inside it.
- The four passing teeth:
  - 5777 = 53 * 109, ranks 27, 27, with 54 | 5778;
  - 422659 = 163 * 2593, orders of 2: 162, 81;
  - 839159 = 647 * 1297, ranks 108, 324, with gcd 648;
  - 3865319 = 487 * 7937, ranks 27, 81.
- Prior art: 5777 is a strong Lucas pseudoprime.
- The fixed witnesses are part-blinded by depth itself.

### 4.5 The tooth gears (K112, PROVED in the kernel)

`LineSK112GearMirror.lean`, importing K111; 6 theorems, audit in `session170_axioms.txt`:
- `gear_coprime`: a N + e is coprime to N (Bezout pair e, -e a).
- `gear_strike`: (a N + e) | (N w + s) iff (a N + e) | (w - s e a), for e, s = +-1. The reason:
  N (w - s e a) = (N w + s) - s e (a N + e).
- `toothP_gear`, `toothM_gear`: a tooth w = abN + e(a + b) has w - e a = b (a N + e); a tooth w = abN + (b - a) has
  w + a = b (a N + 1) and w - b = a (b N - 1).
- `band_gear_P`, `band_gear_M`: a composite all-deep member below F^3 is struck by a gear at its mirror offset
  (through `toothP_of_deep`, `toothM_of_deep`, K110).

Audit: LineSAxioms 1455 lines, 0 sorryAx; the six names depend on propext and Quot.sound, and the two band theorems
also on Classical.choice.

Read in the column coordinate: the gear a N + e is a member of the window column w = a. It strikes the band on the four
walks w = a + k(a N - 1) (left members, e = -1), w = a + k(a N + 1) (right members), and their mirrors from -a. The k-th
point of the walk from a lies in the strip of origin k a at offset a - k: the tooth (aN -+ 1)(kN +- 1). The smaller
factor of a band tooth is at most sqrt(F^3) < N^(3/2), so a <= A_L with A_L = 3, 7, 11, 20, 36 at L = 1..5 [COMPUTED].

The strike mass M_L = sum over G_L of 2/d is at most sum over a <= A_L of 4/(a N - 1), which is at most
4(1 + ln A_L)/(N_L - 1) [PROVED]. With A_L <= sqrt(N_L) this sums over L to a finite value: the tooth side converges.

| L | gears in G_L | M_L | bound | aligned own-level band columns | twin | tooth (square) | share | share * 3^L | share / M_L |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 0.31470 | 0.49379 | 31 | 21 | 10 (2) | 0.3226 | 0.968 | 1.03 |
| 2 | 7 | 0.10714 | 0.22233 | 143 | 124 | 19 (1) | 0.1329 | 1.196 | 1.24 |
| 3 | 11 | 0.03297 | 0.08442 | 732 | 696 | 36 (4) | 0.0492 | 1.328 | 1.49 |
| 4 | 14 | 0.01147 | 0.03295 | 3969 | 3905 | 64 (1) | 0.0161 | 1.306 | 1.40 |
| 5 | 21 | 0.00390 | 0.01258 | 26195 | 26052 | 143 (2) | 0.0055 | 1.327 | 1.41 |

[COMPUTED, `session170b.py`, Miller-Rabin exact below 3.2 * 10^9. The counts at L = 2, 3 equal the hold-out's band
counts: 143 = 124 + 19, 732 = 696 + 36.] Mechanism of the share [HEURISTIC]: a deep tooth needs two deep primes, and
each deep prime costs the class +-1 mod N_L, a factor 3^-L among primes. The share/M_L ratio near 1.4 is the larger
chance that a cofactor m/d is prime (it is smaller than m).

### 4.6 What the two classes say together

A separating object must read the strikes of G_L: the factorization of the member, in one of its forms (the digits
(o, f), the group (Z/m)*, the roots mod m, the step targets). Every object that does not read them is in class S, or it
reads a structure on which a strike of G_L leaves no trace: norms multiply (A_v), units generate the whole group
(the unit index), a square tooth has the root count of a prime.

## 5. Goal tests of the SIGHTED objects

What the test decides, written first: whether the object, at a level L and without a given column, outputs an aligned
band column that it sights as a twin column, at unboundedly many L. That is production, against deciding a column
handed to it.

| object | decides | produces | the number |
|---|---|---|---|
| R0 square condition / row 20 tooth gears | a given w: one square test, or a gcd with the gears of G_L | the tooth set, explicitly: (a, b, e) -> w | 0 twin columns produced. The tooth set is 87, 415, 1644, 6098, 21572 values of w in the band at L = 1..5, a fraction 0.34, 0.15, 0.064, 0.026, 0.010 of it [COMPUTED]. Its complement within the aligned set is bandOpen itself (`band_open_iff`) |
| 15 CK certificate | a given column, from 6y and its factorization | none | 0. It needs the column and the factored index as input (line Y's precedent) |
| 9 the slot's step targets (K77) | a given row column | none | 0. The step targets are the divisors of the given slot |
| 14(b) two-unit equation, prime generators | a given pair (pi, rho) | a point needs the pair | 0 on the record; as a producer at growing v, a generic lattice holds no band point from v = 5 (WCV with F^3: ln bound -93.39 at v = 5) |
| 19 sizes, window | a given window column (P1) | window points of A_v | the converging statement: OPEN, generic expectation against it from v = 5 (S166) |

None passes. Counts: 5 SIGHTED objects (R0 = 20, 9, 14(b), 15, and 19 in the window); 0 produce a column.

The shadow: each sighted object reads the strikes of G_L from the member given. The strikes are the factorization, read
as digits, a group, roots, or divisors. Every producer on the record (towers, norm forms, the DTA base, the mirror, the
sieve of the non-deep gears) supplies depth, which a tooth has too: the towers' own band columns at L = 2 are the tooth
columns 5778 and 17442.

## 6. Counterpoint and adjudication

**For each BLIND verdict, what could still make the object see, and whether the record decides it.**

| object | what could make it see | does the record decide it |
|---|---|---|
| depth, alignment, mirror (class S) | another level | yes: blind at every level (4.1) |
| the same | composition with the strips | yes: the strips are exact on the tooth side only; the composite is the zone certificate (`zone_twin`), sighting by position |
| towers | the quantifier "the tower's members prime" | the record decides that the towers leave the band from L = 3 (K111); at L <= 2 their band columns are teeth |
| points of A_v | prime generators (row 14(b)) | the composite is SIGHTED by definition; OLE2 (not run) asks whether such points carry the own-level twin columns at L = 2 |
| unit index | a different group: the image's structure (cyclic for a field, not for (Z/m)*) | that is "the residue ring is a field", the primality itself; the index as computed is blind (all 57 tooth members index 1) |
| sizes in the band | composition with position (strips, zones) | yes: zones sight the twin side exactly (`zone_twin`), strips do not separate |
| root counts (PARTIAL) | read with multiplicity, or composed with a square test | the composite separates (square teeth are visible to isqrt) but it still decides only |
| B (PARTIAL) | the signed digit form | that is R0 |

**Counterpoint 1.** The owner's mirror walk is here: the teeth are walks from the window's own columns and their
mirrors (K112). A structural law about the walks could force a column off all of them.
**Adjudication.** The walks are explicit: 4 per gear of G_L, and G_L has 4, 7, 11, 14, 21 gears at L = 1..5. A column
off every walk is twin when it is aligned. But alignment is class S, and an aligned column's existence is the open part.
Kept: the walks are the coordinate for any argument that a column can be kept off the teeth by construction.

**Counterpoint 2.** The strike mass converges, so the teeth cannot block the band at large L.
**Adjudication.** They cannot block it by count, if the aligned set is spread like the residues (HEURISTIC). The count
needs the aligned set first, and its existence in the band at growing L is class S, the open part. The convergence is
kept as a law (TSC) and a constraint (C41).

**Counterpoint 3.** The fixed witnesses missed only 4 of 58 tooth columns; with a second witness they might separate
with 0 exceptions on this set.
**Adjudication.** Any fixed set of witnesses has pseudoprime exceptions somewhere, and depth raises their rate (4.4):
the deep factors share the factor N with 6y. A separating witness set on a finite set still decides only (row 15's
goal test).

**What the table decides.** Telling a prime member from a tooth member is reading the strikes of G_L. The record's
producers do not read them. The record's deciders read them from the member given.
**What it leaves open.** A producer whose output avoids the strikes of G_L by construction. The one such avoidance on
the record is by position: the zones, where `tooth_strip` puts no tooth. In a zone the second member's primality is
its depth, so any producer of depth that lands in a zone produces a twin column.

## 7. The next statement

### 7.1 Statement: ZAL at the own level, by segment (ZLO)

**ZLO(L).** At level L, every zone segment between the strips of origins o and o + 1, 1 <= o <= N_L/8 (the w with
oN + o + 2 <= w <= (o + 1)N - o - 3), holds a column w with 3 not | w and both members all-deep at L.

- What it proves: ZLO at unboundedly many L gives bandOpen at those L: an aligned column in a zone is a twin column
  (`zone_twin`), of level >= L with both members in the band (`band_open_iff`). Then twinUnb follows
  (`band_twin_unb`). It is no rung of the levelFree chain.
- Kernel laws on it:
  - K110 `zone_twin`, `tooth_strip`, `band_cert`, `band_open_iff`, `band_twin_unb` and K112 `band_gear_P`,
    `band_gear_M` give the implication and the reason the zone is tooth-free;
  - K89 `tower_deep` gives depth to tower columns;
  - K111 `band_tower`, `band_twist` decide that the towers supply no zone column from L = 3 on.
  - K50-K112 do not decide ZLO.
- Relation to the record: ZAL (S167) asks for an aligned column of level >= L in each segment; it held at v = 3, 4, 5 on
  the manager's check. ZLO restricts to the own level (3 not | w), where depth is primality or a tooth (OLD).
- Filter (section 12): the twin-producing step is `zone_twin`, a position certificate on a column whose depth is given:
  the band form of P1 (the window certificate reads depth below F^2; the zone certificate reads depth below F^3 off the
  strips). The existence of the aligned column carries no input outside Sh1 to Sh6 on the record; that is the open part.
  The step is P1 in band form; the existence step passes neither P1 nor P2 yet.

### 7.2 Goal test (written first: whether ZLO can hold at unboundedly many L)

Expected own-level aligned columns in the shortest segment (o = N/8, length 3N/4 - 4, two thirds own-level), at the
band's own-level aligned density [HEURISTIC; densities from `session170b_out.txt`: 732/17068, 3969/156172,
26195/1413292]:

| L | segments | shortest segment, own-level w | aligned density | expected in it | P(empty), Poisson | expected empty segments (upper estimate) |
|---|---|---|---|---|---|---|
| 3 | 20 | 78 | 0.0429 | 3.35 | 0.035 | 0.70 |
| 4 | 60 | 240 | 0.0254 | 6.1 | 0.0022 | 0.13 |
| 5 | 182 | 726 | 0.0185 | 13.5 | 1.4 * 10^-6 | 0.0003 |

Segments at smaller o are longer and sit lower in the band, where the density is larger. The expectation per segment
grows like N_L/(ln N_L)^2, so ZLO passes its goal test from L = 4 on (HEURISTIC), and it can fail at L = 3.

### 7.3 The test, pre-registered (run by the manager after the session: holds at L = 3, 4, 5; section 11)

- Statement tested: ZLO(3), ZLO(4), ZLO(5).
- Method: for each segment 1 <= o <= N/8, list the own-level w in it with both members all-deep at L (Miller-Rabin
  exact below 3.2 * 10^9, the tooth gears G_L for the composite members, as in `session170b.py`). Print every segment
  with its count and its least column.
- Prediction: ZLO(4) and ZLO(5) hold. At L = 3 at most 2 segments are empty.
- Breaking instance: an empty segment at L = 4 or 5. Then ZLO is FALSE AS STATED at that L, with the segment's origin o.
- Child if it breaks: ZAL in the record's form (level >= L) at that segment, and the segment read against the
  strike classes of the non-deep gears.
- Child if it holds: the producer side. ZLO says a blind producer of depth suffices in a zone. The next object is a
  construction of depth below F_L^3 at growing L that is not a polynomial of degree below 3^L (C37) and not a generic
  norm (WCV), read in the zones.

## 8. Mechanism, constraints, shadow

**Mechanism.**
- On the aligned set of the band only the tooth gears strike: G_L = {a N +- 1 prime, a <= A_L}.
- Each gear strikes at the mirror offsets +-a of its own column index (K112): the teeth are walks from the window's
  columns.
- Telling a prime member from a tooth is reading these strikes.
- Depth is fixed by the non-deep gears. Every producer on the record supplies depth and nothing else, so it is blind.
- The strikes of G_L are confined to the strips (`tooth_strip`) and their mass converges (TSC).
- So the separation is not where the difficulty sits: a producer of depth landing in a zone needs no separation.

**Constraints the next statement must respect:**
- C39 (new, K112): on the aligned set of the band, a tooth is a strike of a gear a N + e of G_L at w = s e a mod
  (a N + e). No law may separate tooth from twin columns without reading these strikes.
- C40 (new, PROVED, 4.1): an object built from depth and from the gears below F_L or not deep at L is constant on the
  aligned own-level columns below F^3. No such object separates, at any level.
- C41 (new, PROVED, TSC): the strike mass of G_L is at most 4(1 + ln A_L)/(N_L - 1), summable over L. A law may not
  treat the teeth as a growing share of the aligned band set.
- C37, C38, C36, C20; WCV at F^2 and F^3; DSO; ZAL; the section 12 filter.

**The shadow** (the unstick form, `unstick_S.md` section 45): a producer of depth below F_L^3 at growing L. The tooth
side does not need sighting there, if the producer lands in a zone. Candidates:
- (a) the zones read with the record's producers (A_1 cone, rulings, glue);
- (b) a producer whose outputs avoid the walks of G_L by construction (a CRT condition on the finite list G_L);
- (c) the base's legs (FBD) read in the zones, where one divisibility and the partner's depth suffice.

## 9. Laws and scorecard

| name | statement | status |
|---|---|---|
| GMS | gear a N + e strikes N w + s iff w = s e a mod (a N + e); every band tooth carries such a gear | PROVED, kernel K112 (`gear_strike`, `toothP_gear`, `toothM_gear`, `band_gear_P`, `band_gear_M`) |
| CLS | class S objects (depth, non-deep and sub-F gears) are constant on the aligned own-level columns below F^3; depth at any level is blind | PROVED, written (4.1) |
| ROW | the number of x mod m with T^k(x) = +-1 is 3^(k omega(m)) for all-deep m | PROVED, written (4.2); COMPUTED 0 mismatches at L = 2 |
| BDN | B in base N_L is +1 at a band tooth member iff both factors are = +1 mod N_L | PROVED, written (4.3); COMPUTED 57 of 57 |
| FWD | fixed witnesses pass at a deep tooth when the witness's order at each factor divides gcd(group order, 6y), which contains N_L | WRITTEN (4.4); 4 of 58 tooth columns pass |
| TSC | M_L <= 4(1 + ln A_L)/(N_L - 1); summable over L | PROVED, written |
| TSH | the tooth share of own-level aligned band columns is about 1.3 * 3^-L | MEASURED, L = 1..5 (0.968, 1.196, 1.328, 1.306, 1.327 times 3^-L) |
| UIB | the unit index is 1 at every tooth member for every relative Galois twist | COMPUTED, 57 hold-out and 3 core tooth members |
| ZLO | ZAL at the own level, by segment | OPEN; test pre-registered (7.3) |
| OLE, OLE2 | as in S168, S169 | OPEN; tests not run |

| asked in the brief | outcome |
|---|---|
| record points 1-6 | applied (section 1; `session169.md` section 11) |
| gate: hold-out counts and the square condition | reproduced (2.1, 2.2) |
| the table, one row per object | 20 rows (section 3) |
| blindness proofs by class | class S (4.1); class O sees omega (4.2) |
| goal tests of the SIGHTED objects | none passes; 5 sighted, 0 produce (section 5) |
| counterpoint and adjudication | section 6 |
| the next statement | ZLO, pre-registered (section 7) |

**Kernel / written / computed.**
- Kernel: K112 `LineSK112GearMirror` (6 theorems), audit 1455 lines, 0 sorryAx.
- Written: CLS, ROW, BDN, FWD, TSC; the table; ZLO.
- Computed: the gate, the 20-row table on the core and hold-out, TSH and the tooth set at L = 1..5, the mechanism checks.

## 10. Files

- `session170.md` (this file); `session170a.py`, `session170a_out.txt`; `session170b.py`, `session170b_out.txt`;
  `session170c.py`, `session170c_out.txt`; `session170_axioms.txt`.
- `proofs/LineSK112GearMirror.lean` (imports LineSK111TowerBand); `proofs/LineSAxioms.lean` gains its import and six
  print lines.
- Record points applied in `session169.md` (sections 0, 2.3, 4, 5.1, 7.3, 9, new section 11) and
  `session169c_out.txt` (the composite's row struck); `unstick_S.md` sections 44 and 45; `line_S_construction.md`;
  `STATE.md`; `TREE.md`.

## 11. Record (S171): the manager's check of S170

- Checked independently by the manager:
  - S170 and K112 committed and pushed (929c025);
  - `LineSK112GearMirror.lean` rebuilt alone, olean written, exit 0, empty log;
  - own axiom audit: `gear_coprime`, `gear_strike`, `toothP_gear`, `toothM_gear` on [propext, Quot.sound],
    `band_gear_P` and `band_gear_M` adding Classical.choice, no sorryAx;
  - the six statements read and their algebra checked by hand;
  - `LineSAxioms.lean` rebuilt, 1455 lines, 0 sorryAx, 0 errors, identical to `session170_axioms.txt`;
  - in the manager's own script: G_L, A_L = 3, 7, 11, 20, 36 and |G_L| = 4, 7, 11, 14, 21; M_L and the bounds; the
    aligned, twin, tooth and square-tooth counts at L = 1..5; the ZLO goal-test inputs (segments 2, 6, 20, 60, 182;
    expectations 3.39, 6.12, 13.47; P(empty) 0.0338, 0.00219, 1.41e-6); the hold-out counts at L = 2, 3.
- Not checked: the class S proof (read only), BDN at 57 of 57, the four fixed-witness passes, the unit index at the 57
  hold-out tooth members, the strip counts, the root-count law.
- ZLO(3), ZLO(4), ZLO(5): COMPUTED by the manager, holds. Every segment 1 <= o <= N/8 holds an own-level aligned
  column: L = 3, 20 segments, 0 empty, least count 2, 105 columns; L = 4, 60 segments, 0 empty, least count 2, 580
  columns; L = 5, 182 segments, 0 empty, least count 7, 3410 columns. All are twin columns, as `zone_twin` (K110)
  forces; that part checks the script. The prediction of 7.3 held at the three levels. ZLO at unboundedly many L:
  OPEN.
- Endpoint convention. The band of `session170b.py` is the w with F^2 <= N w + 1 < F^3. It includes w = N - 2, whose
  right member is N(N - 2) + 1 = F^2 = (N - 1)^2, itself a tooth (a = b = 1, e = -1). The manager's band starts at
  w = N - 1. So my own-level band counts (17068, 156172, 1413292) and tooth-set counts (87, 415, 1644, 6098, 21572)
  each exceed the manager's by that one column. The aligned counts agree: the column w = N - 2 is not aligned at L = 1..5 [COMPUTED: the left
  member 287 = 7 * 41, 2807 = 7 * 401, 235223 = 71 * 3313, 2122847 = 1321 * 1607 is not all-deep at L = 1, 2, 4, 5; at
  L = 3 the right member is 161^2 = (7 * 23)^2]. No law or verdict changes.
- The manager's goal test of statement (b) of session 145 section 8 at level 3 is recorded in `session171.md`.
