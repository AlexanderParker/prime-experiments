# Session 111, line S: edge reciprocity between two twin bases (the forward edge and the reverse reading)

Parent: session 110 (the 2-part law for every base, K71). Spawned by the peer's point for the record (the base side is
decided by congruence classes of b, the supply side is general twin pairs n', so something must tie n' to n) and by the
S106 law that the construction fixes the teeth of n's own pair.

Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 1. Pre-registration (written before any computation)

Coordinates. Twin bases n < n'. x = 6n, y = 6n'. A = 3n + 1, B = 3n - 1, AB = 9n^2 - 1, x^2 - 4 = 4AB = L R (L = 6n - 2,
R = 6n + 2, the neighbors of n's pair). n's members (own gears) q = 6n + eps; n''s gears q' = 6n' + eps'.
- Forward edge: q' collects x (6n read at n''s gears).
- Reverse reading: q collects y (6n' read at n's own gears).

Theory.
(a) Forward half = a character of q' modulo the neighbors. halfIn q' eps' x iff (AB | q') = eps' (q' not dividing AB).
The Jacobi symbol (AB | q') depends on q' modulo 4AB only, so the forward half is a union of residue classes of n'
modulo 2AB = 18n^2 - 2. The modulus is set by L and R (the neighbors), not by 6n -+ 1 (the members).
(b) Neighbors and members are coprime: (12n^2 - 1)(36n^2 - 1) - 12n^2 (36n^2 - 4) = 1. The forward quadratic reading
(modulo 4AB) and the reverse reading (modulo (6n - 1)(6n + 1)) are independent residue conditions on n' (Chinese
remainder): quadratic reciprocity does not carry the reverse reading across.
(c) The self class. If n' = n mod 2AB, then q' = 6n + eps' mod 4AB: the forward gear reads AB, A and B exactly as n's own
member 6n + eps' reads them. At the member, 4AB = 36n^2 - 4 = -3, and (-3 | 6n + eps') = eps'. So the forward half holds
at both gears of every n' = n mod 2AB.
(d) The mirror class. If n' = -n mod 2AB, then q' = -(6n - eps') mod 4AB; the character q -> (AB | q) is even (AB > 0),
so (AB | q') = (AB | 6n - eps') = (-3 | 6n - eps') = -eps'. So the forward half fails at both gears of every
n' = -n mod 2AB.
(e) Parts with no reciprocal form. The 2-part beyond the first square root (j >= 2) and the parts at l >= 5 of r' ask
whether u_n is an l^e-th power at q'. That is a splitting condition in K_n(zeta_l, u_n^(1/l)), K_n = Q(sqrt(AB)), a
non-abelian extension of Q, so no congruence on q' decides it.

What the kernel already decides (read first).
- (a): the half is K69 `halfIn`; its Legendre form and the period are not stated.
- (b): not stated.
- (c), (d): not stated.
- (e): K70 `power_image`, `basin_split` give the parts; their non-congruence is not stated.
- The reverse reading's teeth: K67 `neighbor_tooth_R/L`, `tooth_period`.

Predictions.
- P1 kernel: (a) Legendre form and period, (b), (c), and the self-class reading of A and B go into the kernel; (d) is
  written and measured.
- P2 (a) on data: twin bases n <= 300, primes q' = 6n' + eps' <= 10^6 above 6n + 2: the forward half is constant on
  every (class of n' mod 2AB, eps'): 0 exceptions.
- P3 (c), (d) on data: self class 0 failures, mirror class 0 successes.
- P4 (b) on data: twin pairs n < n' (n <= 300, n' <= 20000), all eps, eps': the 2 x 2 table forward half against reverse
  half has all four cells nonempty and every joint share within 0.05 of the product of its margins.
- P5 the S107 edges (105 at 45 bases, q <= 10^6): 105 recovered; 0 in a mirror class; at most 5 in the self class.
- P6 (e) for l = 5: bases n = 1, 2, 3, 5, 7, primes q' = 1 mod 10 with (AB | q') = 1, q' < 10^7: "u_n is a 5th power
  mod q'" takes both values in every residue class of q' mod 20 AB with at least 20 primes.

Refutation. P2, P3: an exception refutes the law or the script. P4: an empty cell or a deviation over 0.05 refutes the
independence reading. P6: a one-valued class refutes (e) as stated.

Next child, fixed in advance. If the forward edge reads only the neighbors: the cover object becomes twin bases n' in
the forward classes mod 2AB (self class first), with the non-abelian parts free; open the self class n' = n + 2ABt as the
mirror walk of the base (the twin bases on the progression n + (18n^2 - 2) t).

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | (a), (b), (c) and the self reading in the kernel | (a), (b), (c) and (d) in the kernel (K72) | holds, beyond prediction ((d) proved) |
| P2 | 0 exceptions | 0 on 3125108 (class, eps') cells | holds |
| P3 | self 0 failures; mirror 0 successes | self 0 of 7657; mirror 0 of 7632 | holds |
| P4 | four cells, within 0.05 | four cells, largest deviation 0.0001 | holds |
| P5 | 105; mirror 0; self <= 5 | 105 at 45 bases; mirror 0; self 2 (1 -> 33, both gears) | holds |
| P6 | both values in every class with >= 20 primes | 0 one-valued of 8, 30, 160, 192, 400 classes | holds |

## 2. Setup

Kernel file `proofs/LineSK72Mirror.lean` (imports LineSK71Reads). Scripts and outputs:
- `session111.py` / `session111_out.txt`:
  - P2, P3: twin bases n <= 300, all primes q' = 6n' + eps' in (6n + 2, 10^6];
  - P4: twin pairs n < n' <= 20000, all eps, eps';
  - P5: the S107 edges (orbit of 6n under T at levels 1..v_3(n'), twin gears q' <= 10^6).
- `session111b.py` / `session111b_out.txt`: P6, the part at l = 5 at bases 1, 2, 3, 5, 7, primes q' = 1 mod 30 with
  (AB | q') = 1, q' < 10^7, classes mod 60 AB.

## 3. Results

The forward half reads the neighbors (PROVED, `half_ls`, `forward_classes`).
- The gear q' = 6n' + eps' holds 6n in its half iff (9n^2 - 1 | q') = eps'.
- That symbol depends on q' modulo 4(9n^2 - 1) = (6n - 2)(6n + 2) only. So for each eps' the forward half is a fixed
  union of residue classes of n' modulo 2AB = 18n^2 - 2.
- Data: constant on all 3125108 (class, eps') cells, 0 exceptions.

The neighbors and the members are coprime (PROVED, `neighbor_member_coprime`):
(12n^2 - 1)(36n^2 - 1) - 12n^2 (36n^2 - 4) = 1.
- The forward quadratic reading lives modulo the neighbors' product. The reverse reading (6n' at n's own gears) lives
  modulo the members' product (6n - 1)(6n + 1). By the Chinese remainder theorem, either can be chosen freely when the
  other is fixed.
- Data, 306900 quadruples (n, n', eps', eps): table (forward, reverse) = (no, no) 80173, (no, yes) 73267,
  (yes, no) 80139, (yes, yes) 73321. Margins 0.5000 and 0.4776; largest deviation from independence 0.0001.

The self class and the mirror class (PROVED, `self_class`, `mirror_class`).
- n' = n mod 2AB: both gears of n' hold 6n in the half. Mechanism: q' = 6n + eps' mod 4AB, so q' reads AB as n's own
  member 6n + eps' reads it. At the member, 4AB = (6n)^2 - 4 = -3, and (-3 | 6n + eps') = eps'.
- n' = -n mod 2AB: both gears of n' keep 6n out of the half. Mechanism: q' = 4AB - (6n - eps') mod 4AB. 4AB reads as
  6n - eps' there, reciprocity between 6n - eps' and its complement to 4AB carries no sign (one of them is 1 mod 4),
  and the complement is -3 modulo 6n - eps', so the symbol is (-3 | 6n - eps') = -eps'.
- Data: self class 0 failures in 7657 gears; mirror class 0 successes in 7632 gears.

The S107 edges.
- 105 recovered at 45 bases. None is in a mirror class. Two are in the self class: 1 -> 33 at both gears 197, 199
  (33 = 1 mod 16).
- By shape of r' = n' / 3^(v_3 n'):
  - r' = 1: 1 edge;
  - r' = 2: 3 edges;
  - r' = 2^j with j >= 2: 21 edges;
  - r' with an odd prime l >= 5: 80 edges.
- So 101 of 105 edges need a part beyond the quadratic ones (the 4-part or an l-part).

The part at l = 5 has no congruence form (MEASURED).
- Read in classes of q' mod 60 AB at bases 1, 2, 3, 5, 7: both values occur in every class (8, 30, 160, 192 and 400
  classes, each with >= 20 primes).
- Totals: 5th power yes in 0.1996, 0.1959, 0.1990, 0.1998, 0.2020 of the gears. The rate 1/5 is the index of the 5th
  powers in a cyclic group, and it does not depend on the class.

## 4. Mechanism

Two readings, two sets of moduli.
- The forward edge reads 6n at q'. Its quadratic parts are characters of AB, A, B, and by reciprocity each is a
  congruence on q' modulo 4AB, 4A or 4B. These are the products of n's neighbors L = 6n - 2 and R = 6n + 2.
- The reverse reading puts 6n' at n's own gears. It is a congruence on n' modulo the members 6n -+ 1, the S106 teeth.
- The two moduli are coprime by an explicit Bezout identity. Reciprocity therefore carries the reverse reading onto
  the neighbors, never onto the members, and the forward edge is not a congruence modulo n's own pair at any part.

Inside the neighbor classes, the construction fixes two classes for every base.
- The self class n' = n mod 2AB: the gear of n' reads n exactly as n's own member does, and the member always holds n
  (4AB = -3 there). It is always in the half.
- The mirror class n' = -n mod 2AB: always out of the half. Reflecting n' through 0 modulo 2AB swaps the reading at
  6n + eps' for the reading at 6n - eps', and these two members of n's pair read -3 with opposite signs.

These are the mirror pair of the origin of the progression n' = n + (18n^2 - 2) t. The quadratic character q -> (AB | q)
is even, so the reading at -n is the reading at the other member of n's pair.

Parts with no reciprocal form.
- The 2-part from the second square root on (j >= 2): S110 found its first instance dihedral.
- The parts at primes l >= 5 of r': whether u_n is an l^e-th power at q'. This is the splitting of q' in the Kummer
  field Q(sqrt(AB), zeta_l, u_n^(1/l)), whose Galois group over Q is non-abelian (the nontrivial automorphism of
  Q(sqrt(AB)) inverts u_n).
- No congruence on q' decides these parts. The data agree at l = 5, and 101 of the 105 known edges use one of them.

Prior art:
- Quadratic reciprocity and the period of the Jacobi symbol (Gauss, Jacobi).
- The Chinese remainder theorem.
- Kummer theory and Chebotarev density for the non-abelian parts (Kummer; Chebotarev 1926).

## 5. Laws

Kernel file `proofs/LineSK72Mirror.lean` (imports LineSK71Reads; 7 theorems).
- Built alone on one thread; the second build was clean after the cast and name fixes in `half_ls`.
- Audit `session111_axioms.txt`: 954 theorems in 75 files, 0 sorryAx. The new 7 rest on propext, Classical.choice and
  Quot.sound, except `neighbor_member_coprime` (propext and Quot.sound).

- L72.1 `half_ls` PROVED. q prime >= 5, q not dividing 9m^2 - 1: halfIn q eps (6m) iff (9m^2 - 1 | q) = eps.
- L72.2 `class_read` PROVED. q prime != 2, k odd, 4|a| dividing k - q: (a | q) = J(a | k).
- L72.3 `jac_four` PROVED. J(4c | k) = J(c | k) for k odd.
- L72.4 `forward_classes` PROVED. 2(9m^2 - 1) | n1 - n2 and q_i = 6 n_i + eps prime >= 5 (not dividing 9m^2 - 1):
  halfIn q1 eps (6m) iff halfIn q2 eps (6m).
- L72.5 `neighbor_member_coprime` PROVED. 36m^2 - 4 and 36m^2 - 1 are coprime.
- L72.6 `self_class` PROVED. m >= 1, q = 6n' + eps prime >= 5, 2(9m^2 - 1) | n' - m: halfIn q eps (6m).
- L72.7 `mirror_class` PROVED. m >= 1, q = 6n' + eps prime >= 5, 2(9m^2 - 1) | n' + m: not halfIn q eps (6m).
- L72.8 The forward half and the reverse half are independent residue conditions on n'. PROVED through L72.4, L72.5 and
  K67 `tooth_period` (Chinese remainder theorem, written); MEASURED (deviation 0.0001).
- L72.9 The part at l = 5 is not a congruence on q' modulo 60AB. MEASURED (0 one-valued classes at 5 bases).

## 6. Counterpoints and adjudications

- The brief's question, "does reciprocity turn the forward edge into a congruence on n' modulo n's own pair?"
  - Answer: no, at every part. The quadratic parts become congruences modulo the neighbors (4AB), coprime to the pair
    (L72.5). The 4-part and the l-parts have no congruence form.
  - Counterpoint: the pair does enter. At the self and mirror classes the neighbor classes are read through n's own
    members (L72.6, L72.7): the members fix the sign of the forward half at those two classes.
  - Adjudication: the pair fixes two classes of the neighbor modulus. The rest of the classes are set by the characters
    of AB at the other residues, not by the pair.
- P5's 2 edges in the self class.
  - Counterpoint: the self class is one class of 2AB, so a few edges there is what a single class gives.
  - Adjudication: the prediction (at most 5) held. The two are the edge 1 -> 33 at both gears.
- P1 was exceeded: the mirror class, pre-registered as written-and-measured, closed in the kernel through
  `jacobiSym.quadratic_reciprocity_if`.

## 7. Where the line stands

The forward edge n -> n' and the reverse reading are tied only through n's pair at two classes.
- The forward quadratic parts (the half, the first square root of the 2-part) are congruences on n' modulo the
  neighbors 2AB, 2A, 2B, coprime to the members.
- Every base has its self class n' = n mod 2AB in the forward half and its mirror class n' = -n out of it (K72).
- The rest of the forward edge (the 4-part and every part at l >= 5) is a Kummer condition on u_n at q' with no
  congruence form. 101 of the 105 known edges use such a part.

Open items.
- OPEN: every twin base has a successor n' at which every part holds. Next test: the self class as an object. Take the
  progression n' = n + (18n^2 - 2) t (its half is fixed by construction) and read the next part along it: the first
  2-step (A | q'), (B | q') is fixed there too, equal to n's member's reading J(A | 6n + eps'), J(B | 6n + eps'). Which
  shapes r' then hold for every t, and which part is left?
- OPEN: a non-congruence law for the Kummer parts: a structural reason why the l-th power class of u_n cannot avoid
  the twin gears of shape 2r * 3^b. No law in K50-K72 bears on it.
- Measurement only: the joint table of P4; the shape counts of the 105 edges.
