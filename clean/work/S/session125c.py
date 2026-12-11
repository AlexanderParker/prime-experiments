"""Session 125, B3 and part 4 checks.

(1) For every gear 5 <= p < F_5 = 1457: the tooth pair return s(p) = ord+-(3 mod p) (least s with 3^s = +-1 mod p),
    the labelled return ord(3 mod p), and the K84 period P(p) = lcm(ord+-(3 mod A), ord+-(3 mod B)), A, B the
    3-free parts of p - 1, p + 1. Relation of s(p) to P(p): equal, s | P, P | s, neither.
(2) The offset law: gear p = N_j - c strikes N_j w - s iff p | c w - s; checked on every gear and column, j = 1..5.
(3) The scale interval of each twin pair 6y -+ 1, 1 <= y: the scales j with 3^j | y and 6y + 1 < F_j^2 are
    [j0(y), v3(y)]; listed for every open column of j = 1..5.
"""
import sys
from math import gcd

from sympy import isprime, primerange

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def ordpm(a, m):
    if m <= 2:
        return 1
    y, s = a % m, 1
    while y not in (1, m - 1):
        y = y * a % m
        s += 1
    return s


def ordp(a, m):
    y, s = a % m, 1
    while y != 1:
        y = y * a % m
        s += 1
    return s


def free3(x):
    while x % 3 == 0:
        x //= 3
    return x


def lcm(a, b):
    return a * b // gcd(a, b)


pr("# (1) gear p | s = ord+-(3 mod p) | ord(3 mod p) | K84 P = lcm(ord+-(3 mod A), ord+-(3 mod B)) | relation")
rel = {"equal": 0, "s | P": 0, "P | s": 0, "neither": 0}
for p in primerange(5, 1457):
    s, o = ordpm(3, p), ordp(3, p)
    A, B = free3(p - 1), free3(p + 1)
    P = lcm(ordpm(3, A), ordpm(3, B))
    r = "equal" if s == P else "s | P" if P % s == 0 else "P | s" if s % P == 0 else "neither"
    rel[r] += 1
    pr(f"p={p} | {s} | {o} | {P} | {r}")
pr("# relation counts:", rel)

bad = 0
for j in range(1, 6):
    N = 6 * 3 ** j
    F = N - 1
    for p in primerange(5, F):
        c = N - p
        for w in range(1, F - 1):
            for sgn in (1, -1):
                if ((N * w - sgn) % p == 0) != ((c * w - sgn) % p == 0):
                    bad += 1
pr(f"# (2) offset law exceptions, j = 1..5, every gear, column, member: {bad}")


def v3(x):
    k = 0
    while x % 3 == 0:
        x //= 3
        k += 1
    return k


pr("# (3) twin pairs open at some scale j = 1..5: y | 6y-1, 6y+1 | v3(y) | scales j with 3^j | y and 6y+1 < F_j^2")
seen = set()
for j in range(1, 6):
    N = 6 * 3 ** j
    F = N - 1
    for w in range(1, F - 1):
        y = 3 ** j * w
        if y in seen:
            continue
        if isprime(6 * y - 1) and isprime(6 * y + 1):
            seen.add(y)
            js = [k for k in range(1, 40) if y % 3 ** k == 0 and 6 * y + 1 < (6 * 3 ** k - 1) ** 2]
            pr(f"y={y} | {6 * y - 1}, {6 * y + 1} | {v3(y)} | {js}")
out.close()
