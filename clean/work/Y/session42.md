# Session 42: line Y, the twin statement over F_q[t] and the devices of its proofs

Line V parked (owner): OPEN at S2; CA, CA17 and the CRT-symmetry brick recorded (skeleton.md section 5); the
prefix-closure test not run (the fiber of the real prefix at gear 13 holds 3 covering vectors, session 40). No new
computation in this session; the sources below were read from their abstracts and listings, not from the full texts.

## 1. The machine over F_q[t]

q an odd prime power, F_q the field, A = F_q[t].
- Columns: the monic polynomials f of degree n (the window by degree n; q^n columns). Members: f and f + c for a fixed
  c in F_q*, the two teeth (the integer machine's 6k - 1, 6k + 1 with gap 2).
- Rows: the monic irreducibles P of degree d <= n/2. Row P strikes the column f iff P | f or P | f + c, i.e. f = 0 or
  f = -c (mod P): two classes mod P out of q^d, as row p strikes two classes mod p.
- Window (the square-root bound by degree): a reducible polynomial of degree n has an irreducible factor of degree at
  most n/2. So a column of degree n open under the rows of degree <= n/2 is a twin pair (f, f + c) of irreducibles.
  The rung of the degree-n window is floor(n/2); the home rows are the q rows of degree 1, t - a, which strike f when
  f(a) is 0 or -c.
- The twin statement Y(q, c): for infinitely many n, some monic f of degree n has f and f + c both irreducible;
  quantitatively, #{f monic, deg f = n : f, f + c irreducible} is about S(c) q^n / n^2, S(c) the singular series.
What is proved, with the range:
- Bary-Soroker (arXiv:1206.3930; IMRN 2014), Bender and Pollack for pairs (arXiv:0912.1702): for fixed n and q -> infinity
  over odd prime powers, the count is q^n/n^2 (1 + o(1)) (for tuples f + a_1, ..., f + a_r: q^n/n^r).
- Sawin and Shusterman (Annals of Math. 196 (2022) 457-506, arXiv:1808.04001): for fixed q (a power of an odd prime p,
  q above an explicit multiple of p^2; the constant is in their Theorem 1.1 and was not read from the paper here) and
  every n, the twin count with a power-saving error term, via a level of distribution beyond 1/2 for irreducibles and
  Chowla's correlation conjecture over F_q[T].
- Burrin and Issac (Amer. Math. Monthly 128 (2021), arXiv:2101.08038), from an earlier result: if q - 1 has an odd prime
  divisor l, there are infinitely many twin pairs (f, f + 1): X^(l^m) - a and X^(l^m) - a + 1, m >= 0, for a suitable
  a in F_q; this covers every q except q = 2^k + 1.

## 2. The devices, as mechanisms first, beside the machine

Marked [B] where the device uses information that is not a residue of the column mod the rows, i.e. breaks the
CRT symmetry of the brick.

| device (mechanism) | name | proof | the machine's counterpart over the integers |
|---|---|---|---|
| The columns of degree n form a space with coordinates (the coefficients); a row's two classes are subvarieties of it. | the coefficient family as a variety | Bary-Soroker, Bender-Pollack | none: the columns of a window are an interval of integers, with no coordinates beyond their residues. [B] |
| The field size q grows while the degree n and the row degrees stay fixed: the rows up to degree n/2 come in finitely many degree types, each with q^d members. | the large-q limit | Bary-Soroker | none: the integers have no field-size parameter. [B] |
| The two members' factorisation types are independent, each distributed as in S_n. | Galois / monodromy group S_n x S_n of the generic pair | Bary-Soroker | the product over rows (CRT independence of rows), measured on the machine (stripe model, level independence), never proved as a law of one window |
| The number of columns with a given factorisation pattern is the group's share times q^n, with error q^(n - 1/2). | Chebotarev for function fields from the Weil bounds (Lang-Weil) | Bary-Soroker | none in the needed strength; the machine has exact counts over a full period (CRT), not over a window shorter than the period [B: the error term is a size statement] |
| The parity of the number of irreducible factors of f is a quadratic character of a polynomial in its coefficients: mu(f) = (-1)^n chi(disc f) for squarefree f. | Pellet's formula (Stickelberger) | Sawin-Shusterman | none: the machine's parity of the strike count is a product of local indicators, with no expression as a residue symbol of a fixed function of the column [B: the parity is read from the coefficients, not from residues mod rows] |
| In characteristic p, adding p-th powers is additive on coefficients, and on a subspace of columns the discriminant's character becomes a Dirichlet character in the free coordinates: the Moebius function mimicked by characters. | Frobenius additivity, mu restricted to subspaces | Sawin-Shusterman | none: no Frobenius on Z [B] |
| Character sums over the subspaces bounded through the cohomology of the variety, beyond the Burgess range. | geometric Burgess bound from Deligne's Weil II | Sawin-Shusterman | the Burgess bound over Z, in a shorter range [B: analytic size] |
| Irreducibles equidistribute in progressions to moduli beyond the square root of the range. | level of distribution beyond 1/2 | Sawin-Shusterman | Bombieri-Vinogradov reaches 1/2 over Z; beyond it is open (Elliott-Halberstam) |
| The sieve and correlation assembly: the twin count as a correlation of mu at shift c, written through the characters. | Chowla correlations, Heath-Brown-type decomposition | Sawin-Shusterman | present: the machine's rows striking two classes, the inclusion-exclusion of the sieve; it lacks the parity input |
| A map on columns raising the degree, X -> X^l, that keeps irreducibility whenever a residue condition on the constant holds (for the pair X^(l^m) - a, X^(l^m) - (a - 1): a and a - 1 not l-th powers in F_q). One residue check at the base decides every level of the tower. | Capelli's binomial criterion; the tower X^(l^m) | Burrin-Issac | none: no map on integer columns carries an opening (a twin) to a larger window by a residue condition on the seed [B: the map changes the size (the degree) under a residue condition] |

## 3. The first device with no integer counterpart

In the order of the proof that holds for every degree at fixed q (Sawin-Shusterman, the analogue of "twins in every
window"), the first device is Pellet's formula. It converts the parity of the factor count, which no sieve of
residues sees, into a quadratic character of one polynomial quantity of the column. That is exactly the input the
brick says is missing: information that is not a residue of the column mod the rows.

What the counterpart would have to be in the two-tooth machine. A function D on columns, given by a fixed formula in
the column's own coordinates (not its residues mod the rows), and a residue symbol chi, such that for every member N
of every window the parity of the number of rows striking N, counted with multiplicity (lambda of N restricted to the
rows up to its rung), equals +-chi(D). It must hold uniformly at every scale, as Pellet's formula holds for every q and n.

Second device, recorded beside it: the Capelli tower (Burrin-Issac). It is the RIEMANN.md move "a tower in which
counts are exact", in its simplest form: a size-raising map on columns under which openness is decided once, by a
residue at the base. The machine's counterpart would be a map Phi on integer columns with: column open and a residue
condition on the seed imply Phi(column) open in a larger window.

### The smallest exact construction (pre-registered; the next session's test)

Construction PL (the parity law, smallest case).
- Machine: the window of the rung 11 (rows 5, 7, 11; members in (11, 169), the column's members N = 6k +- 1).
- Parity: lambda(N) = (-1)^Omega(N), Omega(N) the number of prime factors of N with multiplicity (for N prime,
  lambda = -1; the rows up to 11 decide whether N is prime, but Omega counts every factor).
- Candidates for D and chi, fixed before computing:
  - D(N) = N + a, with |a| <= 12;
  - chi = the Jacobi symbol (D | M), with M in {5, 7, 11, 35, 55, 77, 385} or 4 times these;
  - also D(N) = N^2 + a with the same ranges.
- Prediction: no candidate equals lambda on all members of the window (0 of the candidates). The best candidate's
  agreement is reported, against the agreement of a uniformly chosen sign (half the members).
- The exact statement this would test: "the parity of the strike count is a fixed residue symbol of a low-degree
  polynomial in N", the counterpart of Pellet's formula in its smallest form. If it fails on the window of 11 for every
  candidate, the parity input of the function-field proof has no counterpart in that form. The next child is then the
  digit form, D computed from N's base-6 coordinates (the column's own coordinates, as the coefficients are f's).
- Refuted by: a candidate agreeing on every member (then it is a parity law of the window of 11, to be tested at the
  next windows).

## Sources

- Sawin, Shusterman, On the Chowla and twin primes conjectures over F_q[T], Annals of Mathematics 196(2) (2022) 457-506:
  https://annals.math.princeton.edu/2022/196-2/p01 ; arXiv: https://arxiv.org/abs/1808.04001
- Bary-Soroker, Hardy-Littlewood tuple conjecture over large finite fields: https://arxiv.org/abs/1206.3930
- Bender, Pollack (pairs over F_q[t], large q): https://arxiv.org/abs/0912.1702
- Burrin, Issac, Infinitely many twin prime polynomials of odd degree, Amer. Math. Monthly 128 (2021):
  https://arxiv.org/abs/2101.08038

Correction (session 43): the Burrin-Issac abstract states twins over F_q for every q >= 3 (known, with elementary
constructive proofs by Hall and by Pollack for different cases); the case l | q - 1 (l odd) with X^(l^m) - a is one of
those cases, quoted there; the paper's own result is odd-degree twin tuples. See session43.md section 0.
