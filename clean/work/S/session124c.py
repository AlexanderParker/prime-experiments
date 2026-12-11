"""Session 124, part 2: the rows of one base along the levels.

Bases n = 1, 2, 3; levels k = 1..12; every prime q < B = 10^8 that is a row of level k of n:
q = +-1 mod 2 * 3^(k+1) (v_3(q^2 - 1) >= k + 1) and T^k(6n) = +-1 mod q (iterate T mod q, int64).
For each row: leg (- : q | T^k(6n) - 1, + : q | T^k(6n) + 1), signed row q* = 1 - 6y (q* = 1 mod 6), column y,
w = y / 3^k, slot 2 - q* = 1 + 6y with full factorization (|slot| < 10^8 + 2, complete), prime or not,
regime (|slot| < F_k^2, F_k = 6 * 3^k - 1), aligned / shared / private, depth(slot) by the D3 formula, v_3(y).
aligned: the slot is prime and a level-k row of n; shared: the slot has a prime factor that is a level-k row of n;
private: neither.
Structural checks (0 exceptions pre-registered): 3^k | y; slot = 1 mod 2 * 3^(k+1); depth(slot) <= v_3(y);
a prime slot has depth v_3(y) >= k; inside the regime, slot prime iff depth(slot) >= k.
"""
import math
import sys

import numpy as np
from sympy import factorint

out = open(sys.argv[1], "w", encoding="utf-8")
B = 10 ** 8
KMAX = 12


def pr(*a):
    print(*a, file=out, flush=True)


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


def T(x):
    return x ** 3 - 3 * x


sieve = np.ones(B, dtype=bool)
sieve[:2] = False
for i in range(2, int(B ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = False
P = np.nonzero(sieve)[0].astype(np.int64)
del sieve
P = P[P >= 5]
e = np.zeros(len(P), dtype=np.int64)
for s in (P - 1, P + 1):
    s = s.copy()
    while True:
        m = (s % 3 == 0)
        if not m.any():
            break
        e += m
        s[m] //= 3
pr(f"primes 5 <= q < 10^8: {len(P)}; with v_3(q^2 - 1) >= 2 (rows of some level >= 1 possible): {(e >= 2).sum()}")
Q = P[e >= 2]
EQ = e[e >= 2]

rows = []
for n in (1, 2, 3):
    x = (6 * n) % Q
    for k in range(1, KMAX + 1):
        x = ((x * x % Q) * x - 3 * x) % Q
        sel = EQ >= k + 1
        hit_m = sel & (x == 1)
        hit_p = sel & (x == Q - 1)
        for q in Q[hit_m]:
            rows.append((n, k, "-", int(q)))
        for q in Q[hit_p]:
            rows.append((n, k, "+", int(q)))
rows.sort()


def is_row(p, n, k):
    """p prime: is p a level-k row of base n, and on which leg."""
    if p < 5:
        return None
    y = (6 * n) % p
    for _ in range(k):
        y = (y * y % p * y - 3 * y) % p
    if y == 1:
        return "-"
    if y == p - 1:
        return "+"
    return None


bad = {"3^k|y": 0, "slot class": 0, "depth<=v3": 0, "prime slot depth": 0, "regime iff": 0}
pr()
pr("# rows: n k leg q q* y w=y/3^k v3(y) | slot = factorization | prime regime class depth(slot)")
cnt = {}
for (n, k, leg, q) in rows:
    qs = q if q % 6 == 1 else -q
    y = (1 - qs) // 6
    if y % 3 ** k != 0:
        bad["3^k|y"] += 1
    w = y // 3 ** k
    vy = v3(y)
    slot = 2 - qs
    if (slot - 1) % (2 * 3 ** (k + 1)) != 0:
        bad["slot class"] += 1
    fac = factorint(abs(slot))
    isp = len(fac) == 1 and list(fac.values())[0] == 1
    dep = min(v3(p * p - 1) for p in fac) - 1
    if dep > vy:
        bad["depth<=v3"] += 1
    if isp and not (dep == vy and dep >= k):
        bad["prime slot depth"] += 1
    F = 6 * 3 ** k - 1
    reg = abs(slot) < F * F
    if reg and (isp != (dep >= k)):
        bad["regime iff"] += 1
    if isp:
        r = is_row(abs(slot), n, k)
        cls = f"aligned({'same' if r == leg else 'opp'})" if r else "private"
    else:
        sh = [p for p in fac if is_row(p, n, k)]
        cls = "shared(" + ",".join(map(str, sh)) + ")" if sh else "private"
    fs = "*".join(f"{p}^{a}" if a > 1 else f"{p}" for p, a in sorted(fac.items()))
    sgn = "-" if slot < 0 else ""
    pr(n, k, leg, q, qs, y, w, vy, "|", f"{slot} = {sgn}{fs}", "|", "P" if isp else ".",
       "regime" if reg else "-", cls, dep)
    c = cnt.setdefault((n, k), [0, 0])
    c[0] += 1
    c[1] += isp

pr()
pr("# rows and prime-slot rows per base and level (pre-registered expectation per base: rows about"
   " 2 (lnln 10^8 - lnln F_k))")
tot_r = tot_p = 0
for n in (1, 2, 3):
    line = []
    for k in range(1, KMAX + 1):
        r, p = cnt.get((n, k), [0, 0])
        line.append(f"k{k}:{r}/{p}")
        tot_r += r
        tot_p += p
    pr(f"n = {n}: " + " ".join(line))
expk = [2 * (math.log(math.log(B)) - math.log(math.log(6 * 3 ** k - 1))) for k in range(1, KMAX + 1)]
pr("expected rows per base and level: " + " ".join(f"k{k + 1}:{v:.2f}" for k, v in enumerate(expk)))
pr(f"total rows {tot_r} (pre-registered about 60, refuted outside [37, 83]); prime-slot rows {tot_p} "
   f"(pre-registered about 17, refuted outside [5, 29])")
pr("structural exceptions:", bad)
out.close()
