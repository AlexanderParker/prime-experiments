"""Exact thresholds of the window against the rows (R.1.4 corrections).

rows: primes h with h^2 <= 6q + 1. window: p with q + 1 < 6p and p <= q.
(a) rows clear of the window: no prime p in the window with p^2 <= 6q + 1.
(b) back-strike possible by size: a prime p in the window with p <= 6h + 1 for a row h.
(c) actual back-strike: a prime p in the window dividing 6h - 1 or 6h + 1 for a row h.
(d) the struck-run law: GC_q <=> the fixed-row machine has an opening in the window.
"""
from math import isqrt
import numpy as np


def sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    s[4::2] = False
    for i in range(3, isqrt(n) + 1, 2):
        if s[i]:
            s[i * i :: 2 * i] = False
    return s


QMAX = 10 ** 6
isp = sieve(6 * QMAX + 2)
pr = np.nonzero(isp)[0]


def largest_prime_le(x):
    i = np.searchsorted(pr, x, side="right") - 1
    return int(pr[i]) if i >= 0 else 0


def smallest_prime_ge(x):
    return int(pr[np.searchsorted(pr, x)])


last_a = last_b = last_c = None
for q in range(7, QMAX + 1):
    lo = (q + 1) // 6 + 1
    H = isqrt(6 * q + 1)
    PH = largest_prime_le(H)
    if smallest_prime_ge(lo) <= H:
        last_a = q
    if smallest_prime_ge(lo) <= 6 * PH + 1:
        last_b = q
print("(a) rows meet the window, last q:", last_a)
print("(b) back-strike possible by size, last q:", last_b)

# (c) actual back-strikes, q <= 20000
for q in range(7, 20001):
    lo = (q + 1) // 6 + 1
    H = isqrt(6 * q + 1)
    for h in pr[pr <= H]:
        h = int(h)
        for v in (6 * h - 1, 6 * h + 1):
            x = v
            f = 2
            while f * f <= x:
                if x % f == 0:
                    if lo <= f <= q:
                        last_c = (q, h, f)
                    while x % f == 0:
                        x //= f
                f += 1
            if x > 1 and lo <= x <= q:
                last_c = (q, h, x)
print("(c) actual back-strike, last (q, row h, window gear p):", last_c)

# (d) the struck-run law at every q, 7 <= q <= 20000 (all integers q)
bad = []
for q in range(7, 20001):
    lo = (q + 1) // 6 + 1
    gc = any(isp[p] and isp[6 * p - 1] and isp[6 * p + 1] for p in range(lo, q + 1))
    rows = [int(h) for h in pr[pr * pr <= 6 * q + 1]]
    fixed = any(all((p * (6 * p - 1) * (6 * p + 1)) % h for h in rows) for p in range(lo, q + 1))
    if gc != fixed:
        bad.append(q)
print("(d) struck-run law fails at q:", bad[:40], "count", len(bad), "last", bad[-1] if bad else None)
