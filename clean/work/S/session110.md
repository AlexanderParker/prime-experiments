# Session 110, line S: the 2-part law for every twin base (the converse of square_block; the 4-part chain for the square bases)

Parent: session 109 (the edge condition prime by prime over r, K70). Spawned by its two open items: the converse of
`square_block` as a law, and the 4-part chain z_2^2 = 2 -+ sqrt R for the square bases.

Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 0. Correction to session 109 (recorded from the peer's check)

Statement (session 109 report): "the least good b is at most 23 at every one" of the 5295 non-square twin bases
n <= 10^5. FALSE AS STATED. Instance: n = 17372 has least good b = 30 (reduced form and direct Jacobi symbol).
Counterpoint: `session109.py` printed the least-b distribution cut to its first 20 keys
(`dict(sorted(least.items())[:20])`), which sums to 5293 of 5295; the statement was read off a truncated table.
Adjudication: the bound 23 is withdrawn; the result it decorated (every non-square twin base n <= 10^5 has a good class,
0 exceptions) is unaffected. Every table in this session is printed in full.

## 1. Pre-registration (written before any computation)

Coordinates. Twin base n, A = 3n + 1, B = 3n - 1, R = 2A, L = 2B. Shape r = 2: n' = 2 * 3^a, q = 4 * 3^b + eps with
b = a + 1. Squarefree kernels: A = alpha * w^2, B = gamma * v^2 (alpha, gamma squarefree, may be even).

Theory.
(a) Reduced r = 2 law. For every b >= 1, q = 4 * 3^b + eps is 5 (eps = 1) or 3 (eps = -1) mod 8, so 2 is a non-square
mod q. With K69 `two_gear` (edge iff (R | q) = 1 and (L | q) = eps) this gives: the r = 2 edge holds iff (A | q) = -1
and (B | q) = -eps. Their product (AB | q) = eps is the half.
(b) Kernel reduction. For q prime not dividing w v: (A | q) = (alpha | q), (B | q) = (gamma | q). The admissible kernel
pairs satisfy alpha = 1 mod 3 and gamma = 2 mod 3 (A = 1, B = 2 mod 3, and 3 divides neither w nor v), and the local
conditions of alpha w^2 - gamma v^2 = 2: (2 alpha | p) = 1 for odd p | gamma, (-2 gamma | p) = 1 for odd p | alpha.
(c) The family reads itself. q = 4 * 3^b + eps = Q_k := 4 * 3^k + eps modulo 8 * odd(alpha gamma) whenever
b = k mod P (P the order of 3 modulo odd(alpha gamma)). So the good classes are the k in [0, P) at which the small
member Q_k of the family itself satisfies (alpha | Q_k) = -1, (gamma | Q_k) = -eps (Jacobi symbols).
(d) Class zero is blocked for every base. k = 0: Q = 5 and 3. (alpha | 3) = 1 since alpha = 1 mod 3, so C- fails;
(A | 5) = (B | 5) = -1 needs A, A - 2 both non-residues mod 5, which no residue pair does, so C+ fails.
(e) Square bases, shapes r = 2^j with j >= 2. q = eps mod 8, 2 is a square; R = 2w^2 gives sqrt R = w sqrt 2, and the
4-part is the quadratic character at q of the element 2 + w sqrt 2 of Z[sqrt 2] (norm 4 - 2w^2 = -L). Its splitting
field over Q is non-abelian (dihedral of order 8), since -L is neither a square nor 2 times a square. So no
congruence class of q decides the 4-part.

What the kernel already decides (read first).
- (a): K69 `two_gear` with K69 `square_block`'s mod 8 step; the reduced form (A, B, -eps) is not stated.
- (b): not stated; elementary.
- (c): not stated; periodicity of the Jacobi symbol (Mathlib `jacobiSym.mod_right`).
- (d): not stated.
- (e): K70 `two_step`, `four_two_square` give the chain; the character of 2 + w sqrt 2 is not stated.
- The converse of square_block: not decided by K50-K70.

Predictions.
- P1 kernel: (a) and (d) go into the kernel (the C- half of (d) at q = 3 mod 4A, the C+ half at q = 5 mod 4A and 4B).
- P2 S109 table: in full, 5295 non-square twin bases n <= 10^5, n = 17372 with least b = 30.
- P3 (c) on data: G(n) from the kernels with the small members Q_k equals G(n) from the session 108 reduced form on
  every twin base n <= 10^5 with period P <= 4000: 0 mismatches. Class 0 good at 0 bases.
- P4 kernel-pair search (alpha != 1, admissible, odd parts from primes dividing 3^L - 1, L <= 36): at least one pair
  with empty good classes AND a solution of alpha w^2 - gamma v^2 = 2 with alpha w^2 = 1 mod 3; that is, the converse of
  square_block fails at some n (expected above 10^6).
- P5 (e) on data: for the square bases 5, 33, 40, 385 and primes q = eps mod 8 with (B | q) = eps, q < 10^6, both
  values of the character of 2 + w sqrt 2 occur in every residue class of q mod 8 * 3 * L holding at least 20 primes.

Refutation. P1: a part not closed is reported. P3: a mismatch refutes (c) or the script. P4: no such pair to L = 36
refutes the prediction and points at a structural proof of the converse (next child: the proof from (b) and (c)).
P5: a residue class with one value only refutes (e) as stated.

Next child, fixed in advance. If P4 holds: the exact counterexample n, its kernels, and whether its Pell family carries
a twin base; then the 2-power cover must use shapes r = 2^j, j >= 2, or j = 0 at those bases. If P4 fails: the proof.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | (a), (d) in the kernel | `two_gear_ls`, `three_block`, `five_block` (K71) | holds |
| P2 | 5295, n = 17372 at b = 30 | 5295; 17372 at 30, 56128 at 27 | holds |
| P3 | 0 mismatches; class 0 good at 0 | 0 of 177 (full A, B); class 0 good at 0 | holds (kernel-only form: see section 6) |
| P4 | an admissible empty pair with a Pell solution | (alpha, gamma) = (28009, 494); n of 169 digits | holds |
| P5 | both values in every class with >= 20 primes | 0 one-valued classes of 24, 168, 192 | holds |

## 2. Setup

Kernel file `proofs/LineSK71Reads.lean` (imports LineSK70Split and Mathlib's Jacobi symbol). Scripts and outputs:
- `session110.py`: P2, the session 109 table in full; P3, the small-member form against the session 108 reduced form
  on the 177 non-square twin bases n <= 10^5 with P(n) <= 4000.
- `session110b.py`: P4, admissible kernel pairs from the odd primes of 3^L - 1, L <= 36 (53 primes; no L had more than
  11), empty classes, Pell solutions.
- `session110c.py`:
  - the counterexample family read directly;
  - P5;
  - shape r = 4 at the square bases (section 3 includes gears below the base);
  - shape r = 1 for every n <= 10^6.
- `session110d.py`: shape r = 4 at the twin square bases n < 3000, gears above the base.
- `session110e.py`: shapes r = 1 and r = 2 together over the admissible pairs, the square kernels included.

Each script has its `_out.txt` file.

## 3. Results

The r = 2 gear reads A and B (PROVED, `two_gear_ls`). The gear q = 12 * 3^a + eps holds 6n iff (A | q) = -1 and
(B | q) = -eps. Every member of the family 4 * 3^b + eps is 5 or 3 mod 8, so 2 is a non-square at every one, and
R = 2A is a square exactly when A is not.

The family reads itself (MEASURED, 0 mismatches on 177 bases). Exponent b and exponent k = b mod P(n) give the same
Jacobi symbols. So the good classes of n are the k in [0, P(n)) at which the small member Q_k = 4 * 3^k + eps of the
family satisfies (A | Q_k) = -1 and (B | Q_k) = -eps.

Class zero is blocked for every base (PROVED for the exact congruences, `three_block`, `five_block`). The members
congruent to 3 mod 4A read A as 3 reads it: (A | 3) = 1, since A = 1 mod 3. The members congruent to 5 mod 4A and 4B
read A and B as 5 does, and two residues two apart are never both non-residues mod 5. Class 0 was good at 0 of the 177
bases.

The kernel pairs. A = alpha w^2 and B = gamma v^2. The good classes depend on the pair (alpha, gamma) of squarefree
kernels, minus the classes where an odd prime of w or v divides q. Admissible pairs have alpha = 1 mod 3,
gamma = 2 mod 3 and the local conditions; 720 admissible pairs with alpha != 1 were built from primes of order <= 36.
One has no good class:

- alpha = 28009 = 37 * 757 and gamma = 494 = 2 * 13 * 19.
- The order of 3 is 18 mod 37, 9 mod 757, 3 mod 13 and 18 mod 19.
- On all 18 small members, k = 0..17, both conditions fail. The table of (alpha | Q+-) and (gamma | Q+-) is in
  `session110c_out.txt`.
- alpha w^2 - gamma v^2 = 2 has solutions with alpha w^2 = 1 mod 3. The smallest base is
  n = 6582948605300180941696632310371045860284439417166677223018463961404272488080326249409073530504860831984005609939167623938157734957770462678324725351173715219249498154885
  (169 digits). Checks: 3n + 1 = 28009 w^2, 3n - 1 = 494 v^2, 3n + 1 is not a square.
- The session 108 reduced form finds no good b in 2..400.
- n is not a twin base (6n -+ 1 composite), and none of the first 40 bases of the family is one.

The square bases at shape r = 4.
- (e) holds on the data: the 4-part is the character of 2 + w sqrt 2 at q. At gears q = 8 * 3^b + eps above the base,
  edge iff (B | q) = eps and (2 + w sqrt 2 | q) = 1: 129 agree, 0 disagree on the 12 twin square bases n < 3000.
  Gears below the base that divide B were left out; at three of them the two sides differ.
- The character takes both values in every residue class mod 24L with at least 20 primes, at n = 5, 33 and 40 (q < 10^7).
- Twin pairs 8 * 3^b -+ 1, b <= 80: b = 2 (71, 73) and b = 10 (472391, 472393).
  - 71 collects n = 5.
  - The pair at b = 10 collects 40, 385, 800, 1045, 1160 and 1925.
  - Neither pair collects 33.

Shape r = 1 (j = 0, the pairs 2 * 3^b -+ 1). The edge is the half alone: (AB | q) = eps, one character.
- Good classes are nonempty at every n <= 10^6, the square bases included; 0 undecided.
- They are nonempty at every one of the 720 admissible pairs and the 75 square kernels, including (28009, 494), which
  has 16 good (k mod 18, eps) classes.
- No admissible pair is empty in both r = 1 and r = 2.
- Twin pairs 2 * 3^b -+ 1, b <= 200: b = 1 and 2 only.

## 4. Mechanism

The r = 2 shape is two characters. Each member q = 4 * 3^b + eps is fixed mod 8, so (2 | q) = -1 everywhere along the
family. The edge is then (A | q) = -1 and (B | q) = -eps, and by reciprocity each symbol depends on q modulo 4A or 4B,
that is, on 3^b modulo the odd parts of A and B. Each exponent class is read by one small member Q_k of the family. The
first members 3 and 5 read every base the same way, (A | 3) = 1 because A = 1 mod 3, so class 0 is blocked for every
base.

A square A blocks every class (`square_block`). A non-square A blocks none by construction. What remains is the joint
behavior of two characters, of conductors about alpha and gamma, on the orbit of 3, and on a small orbit they can fail
together. The pair (28009, 494) is such a case: four primes whose orders of 3 divide 18, and an orbit of 18 members on
which the two characters never give the needed signs at once. The Pell equation alpha w^2 - gamma v^2 = 2 attaches
infinitely many bases n to this pair.

The r = 1 shape is one character, (AB | q) = eps, on the members 2 * 3^k + eps, whose class mod 8 alternates with k.
With one condition instead of two, every admissible pair found has a good class.

Shapes r = 2^j with j >= 2. Here q = eps mod 8, 2 is a square, and the 2-part steps down the chain of square roots:
first (A | q) = 1 and (B | q) = eps, then at j = 2 the character of 2 + w sqrt 2 (square bases) or, in general, of
z_1 + 2 with z_1^2 = R. Its splitting field is dihedral, so no congruence class of q decides it. On the data it takes
both values in every residue class.

The cover object for 2-power shapes is twin pairs 2^(j+1) * 3^b -+ 1. For j = 0 and 1 the construction fixes the
admissible exponents as congruence classes of b modulo lcm(P(n), 2) and P(n). For j >= 2 it fixes the first characters
as congruence classes and leaves the dihedral character free. Nothing in K50-K71 ties a twin pair 2^(j+1) * 3^b -+ 1
to these classes. The construction fixes the classes; whether a twin pair falls in them is open.

Prior art, one line each:
- the Jacobi symbol's period in the lower argument and quadratic reciprocity (Jacobi, Gauss);
- the generalized Pell equation alpha w^2 - gamma v^2 = 2 (Lagrange);
- quadratic characters of 2 + w sqrt 2 and dihedral quartic fields (Dirichlet; Chebotarev 1926).

## 5. Laws

Kernel file `proofs/LineSK71Reads.lean` (imports LineSK70Split; 6 theorems). The audit (`session110_axioms.txt`) covers
947 theorems in 74 files, with 0 sorryAx; the 6 new theorems rest on propext, Classical.choice and Quot.sound.

- L71.1 `nonsq_two_mul` PROVED. If 2 is a non-square mod q, then 2x is a square iff (x | q) = -1 (x nonzero mod q).
- L71.2 `two_gear_ls` PROVED. Gear q = 6n' + eps, n' = 2 * 3^a, q prime >= 5, q dividing neither A nor B: the basin holds
  6m iff (3m + 1 | q) = -1 and (3m - 1 | q) = -eps.
- L71.3 `three_reads` PROVED. A = 1 mod 3 and q = 3 mod 4|A| give (A | q) = 1.
- L71.4 `five_pair` PROVED. q = 5 mod 4|B + 2| and mod 4|B| exclude (B + 2 | q) = (B | q) = -1.
- L71.5 `three_block`, `five_block` PROVED. A gear of shape r = 2 with q = 3 mod 4|A|, or with q = 5 mod 4|A| and mod
  4|B|, never holds 6m.
- L71.6 The small-member law: G(n) = {k mod P(n) : (A | Q_k) = -1, (B | Q_k) = -eps}. MEASURED (177 bases, 0
  mismatches).
- L71.7 The converse of square_block for all n. FALSE AS STATED: n above, kernels (28009, 494).
- L71.8 The converse of square_block for twin bases. OPEN (next test below).
- L71.9 Shape r = 1 has a good class at every base. MEASURED: n <= 10^6 and 795 admissible kernel pairs, 0 exceptions.
- L71.10 Square bases, shape r = 4: edge iff (B | q) = eps and (2 + w sqrt 2 | q) = 1. MEASURED: 129 gears above the base,
  0 disagreements. The dihedral reading (no congruence class decides the character) is MEASURED in every residue class
  with >= 20 primes.

## 6. Counterpoints and adjudications

- Session 109: "least good b <= 23 at every one". FALSE AS STATED (section 0). Instance: n = 17372 at b = 30. A second
  base above 23, n = 56128 at b = 27, is in the full table.
- (c) as pre-registered, with the kernels alpha, gamma in place of A, B.
  - Instance: 33 of 177 bases, for example n = 17 (B = 2 * 5^2). In the class where 5 divides q, the kernel form calls
    class 0 good.
  - Counterpoint: there q is divisible by 5 and cannot be a prime; the full symbol (B | Q) is 0. With the square-part
    classes removed, 0 mismatches.
  - Adjudication: FALSE AS STATED for the kernels alone. The law holds with the full A and B (L71.6), and for the
    kernels minus the classes of w and v. For the search, those classes can only remove good classes, so an empty
    kernel pair gives empty classes at every base of its family.
- Converse of square_block, against the 0 exceptions to n <= 10^6.
  - Instance: n of 169 digits above.
  - Counterpoint: the counterexample bases come from a Pell family whose smallest member is far above 10^6, so the
    earlier range never reached them, and none of the first 40 is a twin base.
  - Adjudication: the statement for every n is FALSE AS STATED; the statement for twin bases stays OPEN.

## 7. Where the line stands

The 2-part law, per shape:
- r = 2: the base condition is (A | q) = -1 and (B | q) = -eps (K71). It is blocked at every base in class zero
  (K71) and at every class when 3n + 1 is a square (K69).
- r = 2, non-square bases: the classes can still be empty when the kernel pair is unlucky, (28009, 494) being the
  first found.
- r = 1: one character. It has had a good class at every base and pair tested.
- r = 2^j with j >= 2: adds a dihedral character that no congruence decides. The square bases are collected there on
  the data: 5 by 71, and 40, 385, 800, 1045, 1160, 1925 by 8 * 3^10 -+ 1.

Open items.
- OPEN: every twin base has a congruence-shape good class (r = 1 or r = 2). Next test: a structural proof for the
  single character of r = 1, (AB | 2 * 3^k + eps) = eps for some k, eps, from AB = 9n^2 - 1 = (3n)^2 - 1, i.e. from the
  Pell form x^2 - delta m^2 = 1 with x = 3n.
- OPEN: the converse of square_block for twin bases. Next test: whether any twin base lies in the Pell family of an
  empty pair. The set of empty pairs grows with L, so this is read per pair, starting with (28009, 494).
- OPEN: the cover: a twin pair 2^(j+1) * 3^b -+ 1 at an exponent in a base's classes, above any bound. Nothing in the
  kernel ties the twin pairs of these families to the classes.
- Measurement only: the full least-b table; the character totals at the square bases.
