"""Session 78 re-check (seconds): which live rows p passing E2 are the first coefficient of a reduced form of
discriminant D = -27(9t^2 - 4), t = 3..10, for p up to sqrt(|D|/3); and the bound sqrt(|D|)/2 below which every
such row is one."""
from math import isqrt


def isprime(n):
    return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))


chi = lambda a, p: 0 if a % p == 0 else (1 if pow(a % p, (p - 1) // 2, p) == 1 else -1)
for t in range(3, 11):
    x = 3 * t
    D = -27 * (x * x - 4)
    A = -D
    out = []
    for p in range(5, isqrt(A // 3) + 1):
        if not isprime(p) or p % 9 not in (1, 8):
            continue
        if chi(x * x - 4, p) != chi(-3, p):
            continue
        red = any((b * b - D) % (4 * p) == 0 and (b * b - D) // (4 * p) >= p for b in range(0, p + 1))
        out.append((p, red, p * p * 4 <= A))
    print(t, D, [(p, r) for p, r, s in out], "above sqrt|D|/2 not reduced:", [p for p, r, s in out if not r])
