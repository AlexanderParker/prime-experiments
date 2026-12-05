# Session 45: the map of line Y finished

Parent: line Y (session 44). Owner's check of session 44 (members below 17^2, bases 6 and 2): r <= Omega everywhere; CF
0 exceptions on the 32 semiprimes; converse instances base 6 {217}, base 2 {35, 49, 65, 133, 155, 161, 215, 217, 235,
259, 287}; three factors base 2 {175, 245}, base 6 none. Added to the record: h = 2 also at 275 in base 6 (session 44
listed 125 for base 6 and 275 for base 2). The foreign-factorisation test is not run. No computation beyond the check
of item 3. Foreground only.

## 1. VF in base 2 (PROVED)

Root bound. Let f = X^n + a_(n-1) X^(n-1) + ... + a_0 with every a_i in {0, 1} (a base-2 digit polynomial). Every complex
root alpha of f has Re(alpha) < 3/2.
Proof. For |z| >= 2: |f(z)| >= |z|^n - (|z|^n - 1)/(|z| - 1) >= 1, so |alpha| < 2. Let |z| >= 3/2 with |arg z| <= pi/4.
Then Re(1/z) >= 0 and Re(1/z^2) >= 0, so Re(1 + a_(n-1)/z + a_(n-2)/z^2) >= 1, and the rest of f(z)/z^n is at most
sum over k >= 3 of |z|^(-k) < 1/(|z|^2 (|z| - 1)) <= 8/9. So |f(z)/z^n| > 1 - 8/9 > 0: no root there. A root is therefore
either in |arg| <= pi/4 with |alpha| < 3/2, or outside that sector with |alpha| < 2, where Re(alpha) < 2 cos(pi/4) =
1.415. In both cases Re(alpha) < 3/2. (n <= 2 is covered by the same lines.)
VF for b = 2. For Re(alpha) < 3/2: |2 - alpha|^2 - |1 - alpha|^2 = 3 - 2 Re(alpha) > 0. A nonconstant factor g in Z[X] of
f_N has g(X) = c prod (X - alpha) over roots of f_N, so |g(2)| > |g(1)|. And g(1) is an integer dividing f_N(1), the
digit sum of N, which is at least 1; so |g(1)| >= 1 and |g(2)| > 1.
Source check. This is the base-2 argument of M. R. Murty, "Prime numbers and irreducible polynomials", Amer. Math.
Monthly 109 (2002) (the lemma and the discussion after Theorem 2: roots with real part below 3/2, then the distances to
2 and to 1), which covers the base-2 case of Brillhart-Filaseta-Odlyzko (Canad. J. Math. 33 (1981)); the write-up on the
AoPS wiki of the same argument ends with "|g(1)| < 1", and the step that closes it is the one above: g(1) is a nonzero
integer. The owner's scan (all 0/1 polynomials to degree 13: largest real part 1.128) and the Odlyzko-Poonen bound
(Re < 1.22 for constant term 1) are inside the bound used. BFO's own text was not read; the proof above is complete in
itself.
So VF holds for every base b >= 2 (PROVED), and with it r(f_N) <= Omega(N) and h(N) >= 0 in base 2.

## 2. The two-sided requirement, corrected

Session 44 item 3 said a formula for lambda would be one-sided. Corrected: parity is two-sided together with the rows up
to the cube root. A member N with no prime factor <= N^(1/3) has at most two prime factors (three factors each above
N^(1/3) exceed N). So for such N: lambda(N) = -1 iff N is prime.
The two-sided requirement for a twin column k (members N- = 6k - 1, N+ = 6k + 1):
- (S) both members are free of the rows up to N+^(1/3) (a residue statement, the machine's own: the sieve by the rows
  below the cube root), and
- (P) lambda(N-) = lambda(N+) = -1 (the parity, the input that is not a residue).
Then the column is a twin column, and conversely. W asks for a column with (S) and (P) in every window.
Over F_q[t] the same holds by degree: f of degree n with no irreducible factor of degree <= n/3 has at most two
irreducible factors, so mu(f) = -1 iff f is irreducible. Where each device supplies the two sides:

| device | side it supplies |
|---|---|
| the sieve by the rows of low degree; level of distribution beyond 1/2 (Sawin-Shusterman, by the abstract) | (S), and beyond the square-root range |
| Pellet's formula: mu(f) = (-1)^n chi(disc f) | (P), read from the coefficients |
| Frobenius additivity: mu as a Dirichlet character on subspaces | (P), made summable |
| character sums beyond the Burgess range (Weil II) | the cancellation in the sums of (P) against (S) |
| Galois group S_n x S_n with Chebotarev (large q) | (S) and (P) at once: the full cycle type of both members; the sign of the Frobenius permutation is (-1)^(n - r), Pellet's parity |
| Capelli tower X^(l^m) - a | (S) and (P) at once for both members: irreducibility itself, from one residue check on a and a - 1 |

Over the integers the machine has (S) (the rows) and lacks (P).

## 3. The certificate through the column's own number

In the machine's words. The column k has the index 6k, the even number between its members: 6k = N+ - 1 = N- + 1.
- Upper member N = 6k + 1. If for every prime q dividing 6k there is an a with a^(6k) = 1 (mod N) and
  gcd(a^(6k/q) - 1, N) = 1, then N is prime. Proof: for a prime p | N the order of a mod p divides 6k and not 6k/q, so
  the full power of q in 6k divides p - 1; over all q, 6k | p - 1, p >= 6k + 1 = N. Conversely a prime N has a
  primitive root, which serves every q.
- Lower member N' = 6k - 1. If there are P, Q with D = P^2 - 4Q, Jacobi (D | N') = -1, gcd(Q, N') = 1, such that the
  Lucas sequence U_0 = 0, U_1 = 1, U_(n+1) = P U_n - Q U_(n-1) has N' | U_(6k) and gcd(U_(6k/q), N') = 1 for every prime
  q | 6k, then N' is prime. Proof: for a prime p | N' the rank of apparition of p divides 6k and no 6k/q, so it is 6k,
  and it divides p - (D | p) = p +- 1; so p >= 6k - 1 = N'. Conversely, for N' prime the norm-one group of the quadratic
  extension is cyclic of order N' + 1 = 6k, and a generator alpha/beta gives such P, Q.
So one number, 6k, with its factorisation into rows (2, 3 and the rows dividing k), certifies both members: the upper in
the multiplicative group mod N+ (order 6k when prime), the lower in the norm-one group mod N- (order 6k when prime).
Each test is two-sided: the certificate exists iff the member is prime.
Names and sources: the N - 1 test (Lucas; Lehmer; Pocklington, Proc. Cambridge Philos. Soc. 18 (1914), with a factored
part F of N - 1 above sqrt N); the N + 1 test (Lucas; Morrison, Math. Comp. 29 (1975) 181-182; Brillhart, Lehmer,
Selfridge, Math. Comp. 29 (1975) 620-647, Theorem 16: the prime divisors of N are +-1 modulo the factored part of N + 1).
Here the factored part is all of 6k, so the bound on F is not needed.
Why it breaks the CRT symmetry. The certificate is arithmetic modulo the member itself (powers and Lucas terms mod N),
read from the column index 6k and its rows. It is not a residue of the member modulo the rows: two columns with the same
residues modulo every row up to the rung have different indices and different groups.
What it does not give. It certifies a twin column; it does not produce one. For a given k it decides both members; W
asks that some k in the window pass, and the certificate says nothing about which k, or whether any. It is primality of
each member in another form, with no statement over a window.

### T1 (pre-registered): the one check
Columns k = 2..47 (the columns with both members in the windows of the rungs 5..13, members in (5, 289)). For each k, by
exhaustive search: upper certified iff for every prime q | 6k some a in [1, N - 1] passes; lower certified iff some
(P, Q) in [0, N' - 1]^2 with Jacobi (D | N') = -1 and gcd(Q, N') = 1 passes for every prime q | 6k at once.
Prediction: the columns with both members certified are exactly the twin columns k = 2, 3, 5, 7, 10, 12, 17, 18, 23, 25,
30, 32, 33, 38, 40, 45, 47 (17 columns): 0 differences; and member by member, certified iff prime: 0 differences.
Refuted by: a difference (a fault in the statements above or in the code).

## 4. The tower's integer shadow

Polynomial level (Capelli; Lang, Algebra, VI.9.1): X^n - a is irreducible over a field K iff a is not a p-th power in K
for every prime p | n, and a is not in -4K^4 when 4 | n. Over F_q with l | q - 1: one check on a decides X^(l^m) - a for
every m, and the twin tower X^(l^m) - a, X^(l^m) - (a - 1) needs a and a - 1 outside the l-th powers. The shift by the
constant 1 stays inside the binomials because constants do not carry.
Integer level. The columns with index 6k = c b^n have upper member c b^n + 1, digit polynomial c X^n + 1 (c < b), a
binomial; the lower member c b^n - 1 has digit polynomial (c - 1) X^n + (b - 1)(X^(n-1) + ... + 1), not a binomial: the
shift by 2 borrows through every digit (the carry again). As a polynomial with one negative coefficient it is c X^n - 1,
a binomial, with roots of modulus at most 1, so its nonconstant factors are worth more than 1 at b >= 3 as well.
Capelli decides both binomials at every level of n -> l n from one check on c. That is the polynomial level only: the
member is prime iff in addition its hidden count is 0.
- X^32 + 1 is irreducible, and 2^32 + 1 = 641 x 6,700,417: h = 1.
- In base 6: X^(2^m) + 1 is irreducible for every m; 6 + 1 = 7, 6^2 + 1 = 37, 6^4 + 1 = 1297 are prime (h = 0);
  6^8 + 1 = 1,679,617 = 17 x 98,801: h >= 1 at m = 3 (hand arithmetic: 17 x 98,801 = 988,010 + 691,607).
The tower's counterpart requirement, precisely. A map T on columns, raising the size (6k = c b^n -> c b^(l n), or any
T with T(k) > k), and one check on the seed column k_0, such that for every m:
- (T1) the polynomials of both members of T^m(k_0) are irreducible (Capelli gives this for the binomials from the check
  on c), and
- (T2) h = 0 at both members of T^m(k_0): the value at b of each irreducible polynomial is prime.
(T1) is available. (T2) is the whole requirement; it fails for the tower X^(2^m) + 1 at b = 2, m = 5 and at b = 6,
m = 3. Over F_q[t] there is no (T2): the member is the polynomial, and its value at a point is not asked for.

## Laws (register)

- VF (PROVED for every b >= 2). Every nonconstant factor of a digit polynomial is worth more than 1 at b; r <= Omega.
- P3 (PROVED). A member free of the rows up to its cube root is prime iff lambda = -1: a twin column is (S) both members
  free of those rows and (P) lambda = -1 at both.
- CK (PROVED; sources Pocklington, Morrison, BLS). The index 6k with its factorisation certifies both members: the
  N - 1 test for 6k + 1 and the N + 1 test for 6k - 1, each two-sided.
- TW (PROVED statement of the requirement). The integer tower needs h = 0 at both members at every level; Capelli gives
  the polynomial level only (2^32 + 1; 6^8 + 1).

## T1 results (`session45.py`)

Columns k = 2..47, exhaustive search for certificates from the index 6k and its prime divisors:
- upper member 6k + 1 certified iff prime: 0 differences (46 members);
- lower member 6k - 1 certified iff prime: 0 differences (46 members);
- columns with both members certified: 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 30, 32, 33, 38, 40, 45, 47 (17 columns), the
  twin columns exactly: 0 differences.
Scorecard: holds.

## Where line Y stands

The map is finished. Over F_q[t] the two-sided requirement (S) and (P) is supplied by Pellet's parity (with Frobenius and
the character-sum bounds), by the full cycle type (large q), or by the Capelli tower. Over the integers:
- (S) is the machine's own (the rows up to the cube root);
- (P) has no digit formula known (PL0 rules out fixed polynomials; the digit polynomial gives B, right at primes, wrong
  exactly where the hidden count h is odd);
- the tower has its polynomial level (Capelli) and lacks (T2), h = 0 at every level;
- the one integer object that is two-sided and not a residue is CK, the certificate through the index 6k; it decides a
  given column and produces none.
OPEN, the exact statement: W in certificate form. For every window there is a column k whose index 6k is the order of an
element modulo 6k + 1 and the order of a norm-one element modulo 6k - 1.

## Next

Next test: the certificate with fixed witnesses, as a strike rule in k that is not a residue. Fix a = 2 for the upper
member (2^(6k) = 1 mod 6k + 1) and one Lucas pair for the lower member (P = 1, Q = -1 where (5 | 6k - 1) = -1, else the
least Q making (D | 6k - 1) = -1). On the columns of the rungs 5..13 and then to 6k < 10^4: the columns the two fixed
tests leave open, against the twin columns; the exact list of false columns and what they are. Prediction to register
then: none below 289; the first false column is k = 184, (1103, 1105), 1105 = 5 x 13 x 17 passing the base-2 test (to
be confirmed by the run, the value is from the standard pseudoprime list).

## Addendum (session 46): the owner's runs

- T1 recomputed by the owner with the Lucas terms by arithmetic in Z_N[x]/(x^2 - Px + Q): columns 2..47, each member
  certified iff prime, 0 differences; both certified = the 17 twin columns, 0 differences. 98,801 is prime, so h = 1
  exactly at 6^8 + 1.
- The next test of this document, run by the owner (MEASURED, 6k < 10^4; not rerun here). Fixed witnesses: upper
  member 2^(6k) = 1 mod 6k + 1; lower member the Lucas pair P = 1, Q = -1 where (5 | 6k - 1) = -1, else the least
  Q >= 2 with gcd(Q, 6k - 1) = 1 and (1 - 4Q | 6k - 1) = -1.
  - No twin column is struck.
  - 15 false columns. The first is k = 63: 377 = 13 x 29 passes the Lucas pair and 379 is prime. Then k = 156
    (935 = 5 x 11 x 17, 937 prime) and k = 184 (1103, 1105). None below 289.
  - The prediction "the first false column is k = 184" is FALSE AS STATED: instance k = 63.
  - With the rows up to the cube root (S) added, 7 remain: k = 63, 305, 450, 780, 910, 963, 1530; every false member
    is a product of two rows (P3). At k = 910 both members are false: 5459 = 53 x 103, 5461 = 43 x 127.
  - Prior art: the false members are the base-2 pseudoprimes and the Fibonacci / Lucas pseudoprimes.
- Line Y is parked (owner, session 46), not closed: OPEN at W in certificate form; map complete (PL0, VF, P3, CK, TW).
