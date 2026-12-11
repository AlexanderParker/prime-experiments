"""Session 91, Part 3 test case: column 87 (521, 523) at level 3, rows by trial division only.

Every row p of a level-3 image has p* = 1 mod 162 (P2), so p = 1 or 161 mod 162. Candidates d in those classes up to
B are tested by iterating T three times mod d; a hit d is a row when it is prime (a composite hit has smaller
prime factors in the same classes, found first)."""
import sys
from sympy import isprime, factorint

B = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
n = 87
X = 6 * n
L = X - 1


def T(x):
    return x ** 3 - 3 * x


X3 = T(T(T(X)))
N3, N3p = X3 - 1, X3 + 1


def star(p):
    return p if p % 6 == 1 else -p


memo = {}


def ends(r):
    if r in memo:
        return memo[r]
    if r % 6 == 5 and isprime(r + 2):
        res = frozenset({r})
    elif r % 6 == 1 and isprime(r - 2):
        res = frozenset({r - 2})
    else:
        res = frozenset().union(*[ends(q) for q in factorint(abs(star(r) - 2)) if q >= 5])
    memo[r] = res
    return res


hits = []
for base in range(0, B + 1, 162):
    for d in (base + 1, base + 161):
        if d < 5 or d > B:
            continue
        x = X % d
        x = (x * x * x - 3 * x) % d
        x = (x * x * x - 3 * x) % d
        x = (x * x * x - 3 * x) % d
        if x == 1 or x == d - 1:
            if isprime(d):
                hits.append((d, "N" if x == 1 else "N'"))
print(f"column {n}, L = {L}; level-3 numbers have {len(str(N3))} digits; trial bound {B}; candidates d = +-1 mod 162")
for d, side in hits:
    e = sorted(ends(d))
    arr = sorted(q for q in factorint(abs(star(d) - 2)) if q >= 5)
    print(f"  row {d} on {side}: k_d = {-(star(d) - 1) // 6}, arrows {arr}, ends {e}, climbs {max(e) > L}")
for name, v in (("N", N3), ("N'", N3p)):
    c = v
    for d, side in hits:
        if side == name:
            while c % d == 0:
                c //= d
    print(f"  {name}: cofactor after the rows found has {len(str(c))} digits, prime {isprime(c)}")
