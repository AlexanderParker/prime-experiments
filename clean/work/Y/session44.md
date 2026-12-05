# Session 44: law VF, the hidden count, the carry test, and the two-sided requirement

Parent: line Y (session 43). Owner's check: B recomputed on rungs 5..13, bases 6 and 2 (members 14 / 37 / 52 / 91, first
disagreement 25, B wrong at no prime, base 2 rung 13: 74 of 91). Base 6 rung 13 gives 67, not 64, when the content's
prime factors are counted (35 = 5(X + 1), 185, 215). Convention adopted: r(f_N) counts the prime factors of the content
of f_N (with multiplicity) plus the nonconstant irreducible factors over Z (with multiplicity); the constant 5 is f_5.
CF restated for all primes, including those below the base. Foreground only.

## 1. Law VF (PROVED for b >= 3; MEASURED for b = 2)

Statement. Let f_N be the base-b digit polynomial of N (digits in [0, b - 1], f_N(b) = N). Every nonconstant factor g in
Z[X] of f_N has |g(b)| > 1.
Source and lemma used (b >= 3). M. R. Murty, "Prime numbers and irreducible polynomials", Amer. Math. Monthly 109 (2002),
Lemma: for f = a_n X^n + ... + a_0 in Z[X] with a_n >= 1, a_(n-1) >= 0 and |a_i| <= H, every complex root a of f has
Re(a) <= 0 or |a| < (1 + sqrt(1 + 4H))/2. (The same root location underlies Brillhart, Filaseta, Odlyzko, "On an
irreducibility theorem of A. Cohn", Canad. J. Math. 33 (1981) 1055-1059, which proves Cohn's theorem for every base
b >= 2.) Digits give H = b - 1 and a_(n-1) >= 0.
Proof (b >= 3). For each root a of f_N: if Re(a) <= 0 then |b - a| >= b > 1; otherwise |a| < (1 + sqrt(4b - 3))/2 <=
b - 1 (as 4b - 3 <= (2b - 3)^2 iff (b - 1)(b - 3) >= 0), so |b - a| > 1. A nonconstant factor g has
g(b) = c prod (b - a) over its roots, c a nonzero integer, so |g(b)| > 1.
Base 2. The root bound available (Odlyzko-Poonen: a 0,1-polynomial with constant term 1 has no root in [0, infinity) and
Re(a) < 1.22) gives |2 - a| > 0.78, not > 1, so the argument does not close; VF in base 2 is MEASURED here (and Cohn's
theorem in base 2 holds by BFO, whose base-2 argument was not read).
Corollary (PROVED for b >= 3). f_N = c g_1 ... g_s (content c, g_i nonconstant irreducible) gives
N = c g_1(b) ... g_s(b) with every |g_i(b)| >= 2, so r(f_N) = Omega(c) + s <= Omega(N). The hidden count
h(N) = Omega(N) - r(f_N) >= 0, and B = (-1)^r(f_N) = lambda(N) iff h(N) is even.
CF, restated. If N = p_1 ... p_k and f_(p_1) ... f_(p_k) has every coefficient below b (no carry), then f_N is that
product (unique digits), each f_(p_i) is irreducible of positive degree or a prime constant (p_i < b), so
r(f_N) = k = Omega(N) and h(N) = 0.

### T1 (pre-registered)
Members of the windows of rungs 5..13, bases 6 and 2: r(f_N) <= Omega(N) on every member (0 exceptions; PROVED in base
6, a check in base 2); the corrected table of session 43 with the content counted (base 6 rung 13: B agrees on 67 of 91,
the owner's count); h(N) by member: the largest h reported.

## 2. The carry test (pre-registered)

Carry-free: f_M f_K (or f_M f_K f_L) has every coefficient below b. Statement S2C: for N = MK with M, K prime (members of
the windows of rungs 5..13), h(N) = 0 iff f_M f_K is carry-free. The direction carry-free => h = 0 is CF. The converse
is tested: an N with a carry and h(N) = 0 has r(f_N) = 2, so f_N = g g' with {|g(b)|, |g'(b)|} = {M, K} and g != f_M,
f_K (a factorisation of the digit polynomial that is not the product of the factors' own digit polynomials).
Prediction: the converse is FALSE AS STATED in base 2, smallest instance 35 = 100011_2, f = X^5 + X + 1 =
(X^2 + X + 1)(X^3 - X^2 + 1), the factors worth 7 = f_7(2) and 5, with X^3 - X^2 + 1 != f_5 = X^2 + 1, while
f_5 f_7 = X^4 + X^3 + 2X^2 + X + 1 has a carry. In base 6: reported, smallest instance if any.
Three prime factors: N = MKL, statement S3C: h(N) = 0 iff f_M f_K f_L is carry-free; same test, smallest instance with a
carry and h = 0 reported (and with a carry and h = 1, the parity changes).

## T1 results (`session44.py t1`)

| base | rung | members | r > Omega | B agrees with lambda | largest h (at) |
|---|---|---|---|---|---|
| 6 | 5 | 14 | 0 | 13 | 1 (25) |
| 6 | 7 | 37 | 0 | 29 | 1 (25) |
| 6 | 11 | 52 | 0 | 39 | 2 (125) |
| 6 | 13 | 91 | 0 | 67 | 2 (125) |
| 2 | 5 | 14 | 0 | 13 | 1 (25) |
| 2 | 7 | 37 | 0 | 32 | 1 (25) |
| 2 | 11 | 52 | 0 | 43 | 1 (25) |
| 2 | 13 | 91 | 0 | 74 | 2 (275) |

- r(f_N) <= Omega(N) on every member, both bases (0 exceptions; PROVED for base 6, a check for base 2).
- With the content counted, the base 6 agreement counts of session 43's B column become 13, 29, 39, 67 (from 12, 28,
  38, 64); base 2 is unchanged (the leading digit is 1, the content is 1). The owner's 67 is reproduced. Session 43's
  table is corrected by this one.
- The hidden count reaches 2: 125 = 325_6 (f = 3X^2 + 2X + 5, irreducible, Omega(125) = 3) and 275 in base 2.
Scorecard: holds.

## T2 results (`session44.py t2`, members of the windows to 17^2)

| base | Omega | members | CF exceptions (carry-free, h != 0) | carry and h = 0 | carry and h odd (parity changed) |
|---|---|---|---|---|---|
| 6 | 2 | 32 | 0 | 1: 217 | 22: 25, 55, 65, 77, 85, ... |
| 6 | 3 | 4 | 0 | 0 | 2: 175, 245 |
| 2 | 2 | 32 | 0 | 11: 35, 49, 65, ... | 16: 25, 55, 77, 91, 115, ... |
| 2 | 3 | 4 | 0 | 2: 175, 245 | 1: 125 |

- S2C (h = 0 iff carry-free, two prime factors) is FALSE AS STATED in the converse direction.
  - Base 2, smallest instance 35, as predicted: f_35 = X^5 + X + 1 = (X^2 + X + 1)(X^3 - X^2 + 1), worth 7 and 5;
    X^2 + X + 1 = f_7, and X^3 - X^2 + 1 != f_5 = X^2 + 1, while f_5 f_7 = X^4 + X^3 + 2X^2 + X + 1 carries.
  - Base 6, the only instance on these windows: 217 = 7 x 31 = 1001_6, f = X^3 + 1 = (X + 1)(X^2 - X + 1), worth 7
    and 31; X + 1 = f_7, X^2 - X + 1 != f_31 = 5X + 1, and f_7 f_31 = 5X^2 + 6X + 1 carries.
- S3C (three prime factors): base 6 holds on these windows (no carry with h = 0 among 4); base 2 has 175 = 5 x 5 x 7
  and 245 = 5 x 7 x 7 with a carry and h = 0 (factors X^2 + 1, X^2 + X + 1, X^3 - X^2 + 1 and X^3 - X + 1).
- The foreign factor (PROVED). A factorisation f_N = g g' with g(b) = M prime and g != f_M has a coefficient of g outside
  [0, b - 1]: a polynomial with coefficients in [0, b - 1] and value M at b is the digit polynomial of M. In every instance
  found the foreign factor has a negative coefficient (X^3 - X^2 + 1, X^2 - X + 1, X^3 - X + 1, X^4 - X^2 + 1).
Scorecard: CF 0 exceptions holds; the converse prediction (FALSE in base 2, smallest 35) holds; base 6 instance 217.

## 3. Against W

What B gives. A reducible digit polynomial (r(f_N) >= 2) certifies that N is composite (VF: each factor has value of
absolute value at least 2). So B is a strike read from the digits, not from residues mod the rows. It never certifies a
prime: f_N irreducible with content 1 happens at primes and at composites (25, 125, ... in both bases; h(N) >= 1 there).
What a twin column needs from a digit-read object. A two-sided statement for both members: an object Phi of the digits
with Phi(N) = open implies N prime, and Phi(N + 2) = open implies N + 2 prime, together with the existence, in every
window, of a column where both are open. Items 1 and 2 give one side only:
- VF: f_N reducible implies N composite;
- CF: carry-free factorisations are exact;
- the hidden count h(N) >= 0.
None of them implies primality, and none places a column where both members' digit polynomials are certified prime.
The owner's note: (ii') with (iii') forces Psi = lambda (completely multiplicative and -1 on primes). So the
requirement of session 43 is: lambda has a formula chi(D(digits)). Even that would be one-sided for W, since
lambda(N) = -1 holds at every N with Omega(N) odd, not only at primes.

## Laws (register)

- VF (line Y, PROVED for b >= 3 via Murty's root lemma; MEASURED for b = 2). Every nonconstant factor g of f_N has
  |g(b)| > 1; hence r(f_N) <= Omega(N), content counted.
- HC (line Y). Hidden count h(N) = Omega(N) - r(f_N) >= 0; B = lambda iff h is even; CF gives h = 0 on carry-free
  products; the converse is FALSE AS STATED (35 in base 2, 217 in base 6), the foreign factor always leaving [0, b - 1].

## Next

Line Y is OPEN at: a digit-read object giving the two-sided statement for both members of a column. The items so far
read only "composite" from the digits. Next test: the foreign factors as objects. The factorisations f_N = g g' with
g(b) prime and g not a digit polynomial (35, 49, 65, ... in base 2; 217 in base 6) are polynomials with negative
coefficients worth a prime at b. Build, for base 2 and members below 17^2, the set of such g. Find the exact rule (in g's
coefficients and the carries of f_M f_K) for when the digit polynomial of a product admits a foreign factorisation,
i.e. when h(N) = 0 despite carries.

Addendum (session 45, owner's recount, members below 17^2): h = 2 also at 275 in base 6 (beside 125); converse
instances (carry with h = 0) base 6 {217}, base 2 {35, 49, 65, 133, 155, 161, 215, 217, 235, 259, 287}; three factors
base 2 {175, 245}, base 6 none. VF is PROVED for b = 2 as well (session45.md section 1). Item 3 is corrected in
session45.md section 2: parity is two-sided together with the rows up to the cube root.
