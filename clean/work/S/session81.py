"""Session 81 re-check (seconds): the exact 2-adic conductor of chi_4, by local classes.

For a column t (x = 3t, F = Q(sqrt(4 - x^2)), O_F = Z[w], w = (d + sqrt d)/2, d = d_F):
chi_4 is unramified at odd primes and trivial on 1 + 16 O_2 and on Z_2^* (session 79). By reciprocity, for a prime
element alpha of O_F with N(alpha) = p prime, chi_4((alpha)) = chi_2(alpha)^-1, and chi_2(alpha) depends only on alpha
mod 16 O_F. (alpha) is in the kernel iff z^4 - 4 z^2 + 2 = x has 4 roots mod p (p splits completely in M_4).
So the kernel of chi_2 on (O/16O)^* is read exactly, one prime per residue class. The least f is the least 2^k with
1 + 2^k O in the kernel (k >= 1), or 1 if all of O^* is.
"""
import sys
from math import isqrt


def isprime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        y = pow(a, d, n)
        if y in (1, n - 1):
            continue
        for _ in range(s - 1):
            y = y * y % n
            if y == n - 1:
                break
        else:
            return False
    return True


def sqrtmod(a, p):
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def fourth(x, p):
    """True iff z^4 - 4z^2 + 2 = x has 4 roots mod p."""
    s = sqrtmod(x + 2, p)
    if s is None or s == 0:
        return False
    return all(pow((2 + e) % p, (p - 1) // 2, p) == 1 for e in (s, -s))


def sqfree_disc(n):  # fundamental discriminant of Q(sqrt n), n < 0
    m, r, q = -n, 1, 2
    core = 1
    while q * q <= m:
        e = 0
        while m % q == 0:
            m //= q
            e += 1
        if e % 2:
            core *= q
        q += 1
    core *= m
    core = -core
    return core if core % 4 == 1 else 4 * core


def least_f(t):
    x = 3 * t
    D = x * x - 4
    d = sqfree_disc(-D)
    c2 = (d * d - d) // 4
    N = lambda A, B: A * A + d * A * B + c2 * B * B
    ker = {}
    for A0 in range(16):
        for B0 in range(16):
            if N(A0, B0) % 2 == 0:
                continue
            vals = []
            for B in sorted({B0 + 16 * j for j in range(-6, 7)} - {0}, key=abs):
                a0 = -d * B // 2
                base = a0 - ((a0 - A0) % 16)
                for i in range(-60, 61):
                    A = base + 16 * i
                    p = N(A, B)
                    if p > 50 and D % p and isprime(p):
                        vals.append(fourth(x, p))
                        if len(vals) == 2:
                            break
                if len(vals) == 2:
                    break
            assert len(vals) == 2 and vals[0] == vals[1], (t, A0, B0, vals)
            ker[(A0, B0)] = vals[0]
    allu = all(ker.values())
    if allu:
        return 1, d
    for k in range(1, 5):
        m = 1 << k
        if all(v for (A0, B0), v in ker.items() if A0 % m == 1 % m and B0 % m == 0):
            return m, d
    raise AssertionError(t)


def v2(n):
    n = abs(n)
    v = 0
    while n % 2 == 0:
        n //= 2
        v += 1
    return v


if __name__ == "__main__":
    A = {2: 4, 3: 4, 4: 16, 5: 1, 6: 2, 7: 4, 8: 16, 9: 2, 10: 2, 11: 4, 12: 16, 13: 1, 14: 4, 15: 4, 16: 16, 17: 2,
         18: 4, 19: 4, 20: 16, 21: 1, 22: 1, 23: 4, 24: 16, 25: 2, 26: 8, 27: 4, 28: 16, 29: 1, 30: 4, 31: 4, 32: 16,
         33: 2, 34: 4, 35: 4, 36: 16, 37: 1, 38: 4, 39: 4, 40: 16, 41: 2, 42: 1, 43: 4, 44: 16, 45: 1, 46: 4, 47: 4,
         48: 16, 49: 2, 50: 4, 51: 4, 52: 16, 53: 1, 54: 2, 55: 4, 56: 16, 57: 2, 58: 4, 59: 4, 60: 16, 61: 1, 62: 4,
         63: 4, 64: 16}
    bad = [t for t in A if least_f(t)[0] != A[t]]
    print("owner table A, t = 2..64: differences", bad)
    out = []
    # x = 2 mod 4: x - 2 = 2^v c or x + 2 = 2^v c, v = 3..8, c odd mod 32; two representatives per class
    for side in (-2, 2):
        for v in range(3, 9):
            row = []
            for c in range(1, 32, 2):
                mod = 1 << (v + 5)
                fs = set()
                for r in range(2):
                    xr = (side + (c << v)) % mod + r * mod  # x = side + 2^v c mod 2^(v+5)
                    t = (xr * pow(3, -1, mod)) % mod + r * mod
                    while 3 * t % mod != xr % mod:
                        t += 1
                    fs.add(least_f(t)[0])
                assert len(fs) == 1, (side, v, c, fs)
                row.append(fs.pop())
            out.append((side, v, row))
            print("x", "-" if side == 2 else "+", "2 = 2^%d c," % v, "c = 1,3,..,31:", row)
