"""Session 110, C: direct check of the counterexample family; the square bases at shapes r = 4 and r = 1 (P5).

1. The pair (alpha, gamma) = (28009, 494): its smallest base n; A = alpha w^2, B = gamma v^2 checked; good classes by
   the reduced form of session 108 for b = 2..400 (expected none); small-member form over the period 18.
2. Square bases (3n + 1 = w^2): the 4-part at primes q = eps mod 24 with (B | q) = eps is the character of 2 + w s,
   s^2 = 2 mod q. Both values in every residue class of q mod 24 L with >= 20 primes, q < 10^7 (P5).
3. Shape r = 4 exactly (q = 8 * 3^b + eps prime, b <= 80): the edge (u^(N/4) = 1, read as V_(N/4)(6n) = 2) equals
   (B | q) = eps and the character of 2 + w s = 1.
4. Shape r = 1 (q = 2 * 3^b + eps): the good classes, (AB | Q_k) = eps at Q_k = 2 * 3^k + eps, k mod lcm(P, 2):
   nonempty at every n <= 10^6? at the square bases? at the counterexample family?"""
from math import isqrt, lcm
from sympy import jacobi_symbol, factorint, isprime, sqrt_mod
from sympy.ntheory import n_order
from sympy.solvers.diophantine.diophantine import diop_DN

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def split2(m):
    e = 0
    while m % 2 == 0:
        m //= 2
        e += 1
    return e, m


def jac_reduced(x, b, sgn):
    e, m = split2(x)
    q8 = (4 * pow(3, b, 8) + sgn) % 8
    j2 = 1 if q8 in (1, 7) else -1
    val = j2 ** e
    if m > 1:
        qm = (4 * pow(3, b, m) + sgn) % m
        s = -1 if (m % 4 == 3 and q8 % 4 == 3) else 1
        val *= s * jacobi_symbol(qm, m)
    return val


def good_reduced(n, b):
    R, L = 6 * n + 2, 6 * n - 2
    if jac_reduced(R, b, 1) == 1 and jac_reduced(L, b, 1) == 1:
        return True
    return jac_reduced(R, b, -1) == 1 and jac_reduced(L, b, -1) == -1


def lucV(P, m, q):
    a, b = 2 % q, P % q
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


# 1. the counterexample family
al, ga = 28009, 494
say(f"1. alpha = {al} = {factorint(al)}, gamma = {ga} = {factorint(ga)}; orders of 3: "
    f"{ {p: n_order(3, p) for p in list(factorint(al)) + [p for p in factorint(ga) if p != 2]} }")
D = al * ga
sols = diop_DN(D, 2 * al)
unit = diop_DN(D, 1)[0]
cands = []
for (x0, y0) in sols:
    for sx in (1, -1):
        x, y = sx * x0, y0
        for _ in range(12):
            X, Y = abs(x), abs(y)
            if X % al == 0 and Y > 0 and (al * (X // al) ** 2) % 3 == 1:
                cands.append((X // al, Y))
            x, y = x * unit[0] + D * y * unit[1], x * unit[1] + y * unit[0]
w, v = min(cands, key=lambda t: t[0])
A = al * w * w
B = ga * v * v
n = (A - 1) // 3
say(f"   smallest base: n has {len(str(n))} digits; A - B = {A - B}; 3n + 1 = A: {3 * n + 1 == A}; A square: "
    f"{isqrt(A) ** 2 == A}")
say(f"   n = {n}")
gr = [b for b in range(2, 401) if good_reduced(n, b)]
say(f"   good b in 2..400 by the session 108 reduced form: {gr}")
gk = [k for k in range(18) for e in (1, -1)
      if jacobi_symbol(al, 4 * 3 ** k + e) == -1 and jacobi_symbol(ga, 4 * 3 ** k + e) == -e]
say(f"   good classes k mod 18 by the small members: {gk}")
table = [(k, [jacobi_symbol(al, 4 * 3 ** k + e) for e in (1, -1)], [jacobi_symbol(ga, 4 * 3 ** k + e) for e in (1, -1)])
         for k in range(18)]
say(f"   table k: (alpha | Q+), (alpha | Q-); (gamma | Q+), (gamma | Q-): {table}")
say(f"   6n - 1, 6n + 1 prime: {isprime(6 * n - 1)}, {isprime(6 * n + 1)}")

# 2. the 4-part character at the square bases
LIM = 10 ** 7
sieve = bytearray([1]) * (LIM + 1)
sieve[0] = sieve[1] = 0
for i in range(2, isqrt(LIM) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
for n in (5, 33, 40):
    w = isqrt(3 * n + 1)
    B, L = 3 * n - 1, 6 * n - 2
    M = 24 * L
    cls = {}
    for q in range(6 * n + 3, LIM + 1):
        if not sieve[q] or q % 24 not in (1, 23):
            continue
        eps = 1 if q % 24 == 1 else -1
        if jacobi_symbol(B, q) != eps:
            continue
        s = sqrt_mod(2, q)
        c = jacobi_symbol((2 + w * s) % q, q)
        cls.setdefault(q % M, [0, 0])[0 if c == 1 else 1] += 1
    big = [k for k, vv in cls.items() if sum(vv) >= 20]
    one = [k for k in big if 0 in cls[k]]
    tot = [sum(vv[0] for vv in cls.values()), sum(vv[1] for vv in cls.values())]
    say(f"2. n={n} w={w} L={L}: classes mod {M} with >= 20 primes: {len(big)}; with one value only: {len(one)} "
        f"{one[:10]}; character +1 / -1 totals {tot}")

# 3. shape r = 4 exactly
sq = [1, 5, 33, 40, 385, 560, 705, 800]
agree = dis = edges = 0
hits = {}
for b in range(2, 81):
    for e in (1, -1):
        q = 8 * 3 ** b + e
        if not isprime(q):
            continue
        N = q - e
        for n in sq:
            w = isqrt(3 * n + 1)
            edge = lucV(6 * n, N // 4, q) == 2
            s = sqrt_mod(2, q)
            pred = jacobi_symbol(3 * n - 1, q) == e and jacobi_symbol((2 + w * s) % q, q) == 1
            agree += edge == pred
            dis += edge != pred
            if edge:
                edges += 1
                hits.setdefault(n, []).append((b, e))
say(f"3. shape r = 4, q = 8 * 3^b + eps prime, b <= 80, square bases {sq}: agree {agree}, disagree {dis}; "
    f"collected: { {k: hits[k] for k in sorted(hits)} }")
tw4 = [b for b in range(1, 81) if isprime(8 * 3 ** b - 1) and isprime(8 * 3 ** b + 1)]
say(f"   twin pairs 8 * 3^b -+ 1, b <= 80: b = {tw4}")


# 4. shape r = 1
def r1_good(n, cap=None):
    A, B = 3 * n + 1, 3 * n - 1
    _, mp = split2(A)
    _, mm = split2(B)
    P = lcm(2, n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
    top = P if cap is None else min(P, cap)
    for k in range(top):
        for e in (1, -1):
            if jacobi_symbol(A * B, 2 * 3 ** k + e) == e:
                return k, e, P
    return None, None, P


emp = []
und = []
for n in range(1, 10 ** 6 + 1):
    k, e, P = r1_good(n, 40)
    if k is None:
        if P <= 40:
            emp.append(n)
        else:
            k, e, P = r1_good(n, 20000)
            if k is None:
                (emp if P <= 20000 else und).append(n)
say(f"4. shape r = 1: n <= 10^6 with no good class: {len(emp)} {emp[:20]}; undecided (P > 20000): {len(und)} {und[:10]}")
say(f"   square bases {sq}: least good class (k, eps, P): {[(n,) + r1_good(n) for n in sq]}")
gk1 = [(k, e) for k in range(18) for e in (1, -1) if jacobi_symbol(al * ga, 2 * 3 ** k + e) == e]
say(f"   counterexample kernel pair: r = 1 good classes (k mod 18, eps) by the kernel: {gk1}")
tw1 = [b for b in range(1, 201) if isprime(2 * 3 ** b - 1) and isprime(2 * 3 ** b + 1)]
say(f"   twin pairs 2 * 3^b -+ 1, b <= 200: b = {tw1}")
with open("session110c_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
