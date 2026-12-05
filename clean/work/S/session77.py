"""Session 77 re-checks (seconds): (1) the cycle identity S(S(S(y))) - y = (y-2)(y+1)(y^3+y^2-2y-1)(y^3-3y+1);
(2) the exact count of classes x mod p passing the right-leg pair of squares, (p - 3 - (3/p) - (-3/p))/4, at the live
rows 5..3000; (3) the columns t <= 60 with no row left (every live row up to the root divides t(9t^2-1)(9t^2-4) or
fails the pair of squares on both legs)."""
from math import isqrt


def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


S = lambda f: padd(pmul(f, f), [-2])
y = [0, 1]
lhs = padd(S(S(S(y))), [0, -1])
rhs = pmul(pmul(pmul([-2, 1], [1, 1]), [-1, -2, 1, 1]), [1, -3, 0, 1])
print("cycle identity:", lhs == rhs)
P = [p for p in range(5, 3001) if all(p % d for d in range(2, isqrt(p) + 1))]
live = [p for p in P if p % 9 in (1, 8)]
leg = lambda a, p: pow(a % p, (p - 1) // 2, p) if a % p else 0
chi = lambda a, p: {0: 0, 1: 1}.get(leg(a, p), -1)
bad = 0
for p in live:
    c = sum(1 for x in range(p) if chi(x + 2, p) == 1 and chi(3 * (2 - x), p) == 1)
    if 4 * c != p - 3 - chi(3, p) - chi(-3, p):
        bad += 1
print("live rows", len(live), "count-formula exceptions", bad)
E5 = []
for t in range(1, 61):
    x = 3 * t
    X = x ** 3 - 3 * x
    root = isqrt(X + 1)
    band = t * (9 * t * t - 1) * (9 * t * t - 4)
    left = []
    for p in live:
        if p > root:
            break
        if band % p == 0:
            continue
        R = chi(x + 2, p) == 1 and chi(3 * (2 - x), p) == 1
        L = chi(2 - x, p) == 1 and chi(3 * (x + 2), p) == 1
        if R or L:
            left.append(p)
    if not left:
        E5.append(t)
print("columns with no row left, t <= 60:", E5)
