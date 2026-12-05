# Session 43: line Y, PL0, and the digit form of Pellet's formula

Parent: line Y (session 42). Owner's checks: Pellet stated correctly; the Sawin-Shusterman abstract confirms the
quantitative twin result and the level beyond 1/2 and gives only "a simple condition" on the field, so 685090 p^2 stays
unconfirmed; the Burrin-Issac abstract states the twin result "for each q >= 3". Foreground only.

## 0. Correction of the record (Burrin-Issac)

From the abstract and listings (arXiv:2101.08038; Amer. Math. Monthly 128(10), 2021): "there are infinitely many pairs of
monic irreducible polynomials over F_q that differ by a fixed constant, for each q >= 3" is the known theorem the paper
starts from, with elementary constructive proofs by Hall and by Pollack for different cases. The case "q - 1 has an odd
prime divisor l", with the pair X^(l^m) - a, X^(l^m) - a + 1, is one of those cases, quoted in the paper. The paper's
own contribution is a family of odd-degree twin tuples, related to Wieferich primes and the Bell numbers. The exact
theorem numbering and hypotheses were not read from the body. Session 42's line "Burrin and Issac ... if q - 1 has an odd
prime divisor ..." is corrected to: twins over F_q for every q >= 3 (Hall, Pollack, as stated by Burrin-Issac); the
Capelli tower X^(l^m) - a is the construction for the case l | q - 1, l odd.
The Capelli step itself (PROVED, standard: Lidl-Niederreiter, Thm 3.75): for l an odd prime dividing q - 1 and b in
F_q*, X^(l^m) - b is irreducible over F_q for every m >= 0 iff b is not an l-th power in F_q. So a twin tower needs a
and a - 1 both outside the l-th powers.

## 1. PL0 (PROVED)

Statement. For every polynomial D in Z[N] and every modulus M >= 1, the function N -> (D(N) | M) (Jacobi symbol) differs
from lambda(N) = (-1)^Omega(N) at some member N = 6k +- 1 (at some scale).
Proof. If D(N) has a common factor with M at some member N, the symbol is 0 there while lambda is +-1: done. Otherwise the
symbol is periodic in N with period dividing M (D(N) mod M depends on N mod M; the Jacobi symbol mod M depends on
D(N) mod M), so on the members it is constant on each class c mod 6M with gcd(c, 6M) = 1. Fix such a class c. By
Dirichlet's theorem it holds a prime N (lambda = -1). It also holds a product of two primes: take a prime p not
dividing 6M, then a prime q = c p^(-1) (mod 6M) (Dirichlet again), and N = pq (lambda = +1). So lambda takes both values
on the class while the symbol takes one: they differ at a member of the class. (The bound 4M of the owner's note covers
the Kronecker variant; M suffices for the Jacobi symbol with M odd, 4M for even M.)
So no fixed-polynomial, fixed-modulus residue symbol is the parity of the factor count. PL is not run as a search.

## 2. The digit form (PROVED dictionary)

For a base b >= 2 and N >= 1 with digits N = sum d_i b^i (d_n != 0), the digit polynomial is f_N(X) = sum d_i X^i in Z[X],
f_N(b) = N, deg f_N = n.
Stickelberger (over F_p, the Pellet formula with q = p). For an odd prime p not dividing the leading digit d_n nor disc f_N:
f_N mod p is squarefree of degree n, and (disc f_N | p) = (-1)^(n - r_p), with r_p the number of irreducible factors of
f_N mod p.
In the machine. Row p strikes N iff p | f_N(b), i.e. iff b is a root of f_N mod p, i.e. iff the linear factor (X - b)
divides f_N mod p. So a strike by row p is one linear factor of f_N mod p at the point b. Stickelberger's r_p counts every
irreducible factor of f_N mod p, at every point and degree. The dictionary:
- N struck by p => f_N mod p has the factor X - b, so r_p >= 1 and the factorisation of f_N mod p contains the strike.
- r_p is a statement about the digit polynomial mod p (all its factors), not about the factors of N. Two members with the
  same digit polynomial mod p (the same digits mod p) have the same r_p, whatever N is.
Over Z (Cohn; Brillhart-Filaseta-Odlyzko, any base b >= 2): if N is prime, f_N is irreducible over Z. So
(-1)^(r_Z(f_N)) = -1 = lambda(N) at every prime N (r_Z the number of irreducible factors over Z, with multiplicity).

### T2 (pre-registered)

Members N = 6k +- 1 of the windows (y, y'^2) of the rungs y = 5, 7, 11, 13, in base 6 and in base 2 (control). Objects:
- A_p(N) = (-1)^n (disc f_N | p), p = 3, 5, 7, 11, where p does not divide d_n disc f_N (undefined members listed).
  (Stickelberger: A_p(N) = (-1)^(r_p), the parity of the factor count of f_N mod p.)
- B(N) = (-1)^(r_Z(f_N)), the parity of the factor count of f_N over Z (with multiplicity).
Reported for each object, base and window: the exact agreement set with lambda (in the file `s43_sets.txt`), its size, and
the smallest disagreement.
Predictions:
- None of the objects agrees with lambda on every member of any window from rung 7 on.
- B agrees with lambda at every prime member (PROVED, Cohn/BFO). Its disagreements are exactly the composite members
  whose f_N has an odd number of factors over Z. In base 6 the smallest is N = 25 = 41_6 (f = 4X + 1, one factor,
  lambda(25) = +1).
- A_p: no structural prediction; the smallest disagreement is reported for each p.
Refuted by: an object agreeing on every member of a window (then it is the lead and is tested on the next windows).

## T2 results (`session43.py`; full agreement sets in `s43_sets.txt`)

Members: 14, 37, 52, 91 in the windows of the rungs 5, 7, 11, 13. Each cell: agree / disagree / undefined, then the
smallest disagreement.

| base | rung | A_3 | A_5 | A_7 | A_11 | B |
|---|---|---|---|---|---|---|
| 6 | 5 | 8/3/3, 25 | 8/3/3, 25 | 9/5/0, 25 | 11/3/0, 25 | 12/2/0, 25 |
| 6 | 7 | 13/10/14, 25 | 19/9/9, 25 | 22/12/3, 25 | 21/13/3, 25 | 28/9/0, 25 |
| 6 | 11 | 13/15/24, 25 | 26/14/12, 25 | 28/18/6, 25 | 32/16/4, 25 | 38/14/0, 25 |
| 6 | 13 | 26/29/36, 25 | 36/23/32, 25 | 48/31/12, 25 | 50/33/8, 25 | 64/27/0, 25 |
| 2 | 5 | 5/7/2, 11 | 6/7/1, 17 | 8/5/1, 7 | 3/10/1, 11 | 13/1/0, 25 |
| 2 | 7 | 15/17/5, 11 | 15/17/5, 17 | 22/13/2, 17 | 12/23/2, 11 | 32/5/0, 25 |
| 2 | 11 | 23/22/7, 13 | 21/21/10, 17 | 25/24/3, 17 | 19/27/6, 13 | 43/9/0, 25 |
| 2 | 13 | 39/39/13, 17 | 35/42/14, 17 | 38/46/7, 17 | 34/46/11, 17 | 74/17/0, 25 |

- No object agrees with lambda on every member of any window, in either base (prediction holds, including rung 5).
- B disagrees at no prime member (0 at every window and base): Cohn / BFO, as proved. Its smallest disagreement is 25 in
  both bases (base 6: 41_6, f = 4X + 1; base 2: 11001_2, f = X^4 + X^3 + 1, one factor each, lambda(25) = +1), as
  predicted for base 6.
- The A_p have no lead: their disagreements start at the smallest members (7, 11, 13, 17 in base 2; 25 in base 6).
Scorecard: holds.

What B is, exactly (PROVED). If N = p_1 ... p_k (primes, with multiplicity) and the digit polynomials multiply without
carries, f_N = f_(p_1) ... f_(p_k), then each f_(p_i) of positive degree is irreducible (Cohn/BFO), unique factorisation in
Z[X] gives r_Z(f_N) = the number of the p_i with f_(p_i) of positive degree, and B(N) = lambda(N) when every p_i exceeds
the base. So B is lambda on the carry-free products; a disagreement of B needs a carry (25 = 5 x 5, but f_25 = 4X + 1 in
base 6, while f_5 f_5 = 25). The carries are the whole difference between B and lambda.

## 3. What an integer counterpart of the constant-field character must satisfy

Pellet works because three things hold at once:
- (i) The value is a character of a polynomial quantity in all the coordinates (chi(disc f)), with the number of
  coordinates growing with the degree.
- (ii) Polynomial multiplication has no carries, so disc(gh) = disc(g) disc(h) Res(g, h)^2 and chi(disc) is
  multiplicative on coprime squarefree products, like mu.
- (iii) Its value on irreducibles is fixed (-1 up to the degree sign).
So an integer counterpart Psi must be a function of N's digit string with:
- (i') Psi(N) = chi(D(d_0, ..., d_n)) for a residue symbol chi and a polynomial D in all the digits;
- (ii') Psi(MK) = Psi(M) Psi(K) for every M, K, across the carries of integer multiplication;
- (iii') Psi = -1 on every prime.
PL0 rules out D fixed in N (no growing coordinates).
Which item 2 objects have these:
- A_p has (i') (disc f_N is a polynomial in the digits) and fails (ii') and (iii'). Its disagreements start at the
  smallest members.
- B has (iii') on every prime above the base (Cohn) and (ii') exactly on carry-free products, and fails (ii') at the
  first carry (25 in base 6 and base 2). It is not of the form (i'): the factor count over Z is not a residue symbol of
  a digit polynomial.
So no item 2 object has all three. The obstruction has a name in the machine's terms: the carries. The digit map
N -> f_N does not turn integer multiplication into polynomial multiplication, and (ii') is the requirement that a
digit-level parity survive the carries.

## Laws (register)

- PL0 (line Y, PROVED). A Jacobi symbol of a fixed polynomial in N to a fixed modulus differs from lambda at some member
  (periodicity against Dirichlet's theorem in each coprime class).
- ST (line Y, PROVED). Stickelberger in the machine: (disc f_N | p) = (-1)^(n - r_p) speaks about the factors of the
  digit polynomial mod p; a strike by row p is the single linear factor X - b among them.
- CF (line Y, PROVED). B = lambda on carry-free products of primes above the base; B = lambda at every prime (Cohn/BFO);
  B's disagreements need a carry.

## Next

Line Y is OPEN at: an integer function Psi of the digits with (i'), (ii') and (iii'). The carry is the obstruction to
(ii'). Next test: the carry as an object. For N = MK in the windows of the rungs 5..13 (base 6), the carry vector of the
product (the digits of f_M f_K minus those of f_MK, as polynomials) and the factor count of f_MK against f_M f_K. Find
exactly which carry patterns change the parity of the factor count. Prediction: a carry changes the parity only when it
merges or splits factors (degree drop or rise of the product polynomial), stated as an exact rule in the carry vector,
0 exceptions.

Correction (session 44): with the content's prime factors counted (the constant 5 is f_5), the base 6 B column reads
13, 29, 39, 67 agreements at the rungs 5, 7, 11, 13 (not 12, 28, 38, 64); base 2 is unchanged. CF holds for every
prime, those below the base included. See session44.md T1.
