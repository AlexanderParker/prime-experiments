"""Session 130: the located part at one base. Window rows, the class count, the floor primes.

N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
A window row of base n at level j: a prime p with p | T^j(6n) -+ 1 and p < F_j^2. Every prime factor of a level-j leg
is +-1 mod N_j and at least F_j, so the candidates p = N_j * c + s (s = +-1, prime, below F_j^2) are complete.
"""
import sys

import numpy as np
from sympy import isprime, primerange

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def N(j):
    return 6 * 3 ** j


def tj(x, j, p):
    x %= p
    for _ in range(j):
        x = (x * x * x - 3 * x) % p
    return x


# ---- floor scales ----
pr("# floor scales j = 1..12: N_j - 1, N_j + 1 prime?")
for j in range(1, 13):
    a, b = N(j) - 1, N(j) + 1
    pr(f"j={j} N_j={N(j)} | {a}: {'prime' if isprime(a) else 'composite'} | {b}: {'prime' if isprime(b) else 'composite'}")

# ---- Part 2 table ----
J, B = 8, 12
cand = {}
for j in range(1, J + 1):
    n_, F = N(j), N(j) - 1
    cs = []
    c = 1
    while n_ * c - 1 < F * F:
        for s in (-1, 1):
            p = n_ * c + s
            if p < F * F and isprime(p):
                cs.append((p, c, s))
        c += 1
    cand[j] = sorted(cs)
pr("# candidate primes per level (p = N_j c +- 1 < F_j^2): " + ", ".join(f"j={j}: {len(cand[j])}" for j in cand))
pr("# least window row of base n at level j, as p = N_j * c + s (c, s), or none")
pr("n | " + " | ".join(f"j={j}" for j in range(1, J + 1)))
none = []
floor_ok, floor_cases = 0, 0
for n in range(1, B + 1):
    cells = []
    for j in range(1, J + 1):
        hit = None
        for p, c, s in cand[j]:
            if tj(6 * n, j, p) in (1, p - 1):
                hit = (p, c, s)
                break
        if hit is None:
            cells.append("none")
            none.append((n, j))
        else:
            p, c, s = hit
            cells.append(f"{p} = {N(j)}*{c}{'+1' if s == 1 else '-1'}")
        for fp in (N(j) - 1, N(j) + 1):
            if isprime(fp) and tj(6 * n, j, fp) in (1, fp - 1):
                floor_cases += 1
                lower_row = isprime(N(j) - 1) and tj(6 * n, j, N(j) - 1) in (1, N(j) - 2)
                expect = N(j) - 1 if lower_row else fp
                floor_ok += hit is not None and hit[0] == expect
    pr(f"{n} | " + " | ".join(cells))
pr(f"# pairs with none: {len(none)} of {B * J}: {none}")
pr(f"# per level: " + ", ".join(f"j={j}: {sum(1 for a in none if a[1] == j)}" for j in range(1, J + 1)))
pr(f"# C4: floor prime rows at level j: {floor_cases}; least window row equal to the expected floor prime: {floor_ok}")

# ---- C5: class count at every prime 5 <= p < 20000 ----
bad, checked = 0, 0
for p in primerange(5, 20000):
    x = np.arange(p, dtype=np.int64)
    level = np.full(p, -1, dtype=np.int64)
    depth = 0
    while (p - 1) % 3 ** (depth + 2) == 0 or (p + 1) % 3 ** (depth + 2) == 0:
        depth += 1
    for k in range(0, depth + 1):
        hitk = ((x == 1) | (x == p - 1)) & (level < 0)
        level[hitk] = k
        x = (x * x % p * x - 3 * x) % p
    for k in range(0, min(depth, 5) + 1):
        if (p - 1) % 3 ** (k + 1) == 0 or (p + 1) % 3 ** (k + 1) == 0:
            checked += 1
            bad += int((level == k).sum()) != 2 * 3 ** k
pr(f"# C5: primes 5 <= p < 20000, levels k <= min(depth, 5): {checked} (p, k) checked; count != 2*3^k: {bad}")

# ---- C6: floor primes, j <= 8 ----
pr("# C6: floor primes p = N_j -+ 1, j <= 8: row classes vs side, level counts, window levels")
for j in range(1, 9):
    for fp, side in ((N(j) - 1, -1), (N(j) + 1, 1)):
        if not isprime(fp):
            continue
        p = fp
        xs = [6 * n % p for n in range(p)]
        cnt = {}
        mism = 0
        for xv in xs:
            lev = None
            y = xv
            for k in range(0, j + 2):
                if y in (1, p - 1):
                    lev = k
                    break
                y = (y * y * y - 3 * y) % p
            leg = pow((xv * xv - 4) % p, (p - 1) // 2, p)
            sidev = 0 if leg == 0 else (1 if leg == 1 else -1)
            should = sidev == side and xv not in (2, p - 2)
            mism += (lev is not None) != should
            if lev is not None:
                cnt[lev] = cnt.get(lev, 0) + 1
        countok = all(cnt.get(k, 0) == 2 * 3 ** k for k in range(0, j + 1)) and max(cnt) <= j
        win = [k for k in range(1, j + 1) if p < (N(k) - 1) ** 2]
        pr(f"j={j} p={p} side={'torus' if side == -1 else 'split'} | rows on the wrong side or missing: {mism} | "
           f"level counts {[cnt.get(k, 0) for k in range(0, j + 1)]} (2*3^k: {'yes' if countok else 'NO'}) | "
           f"window levels {win} | predicted j <= 2k+1: {[k for k in range(1, j + 1) if j <= 2 * k + 1]}")
out.close()
