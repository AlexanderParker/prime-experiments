"""Session 129, Part 2: bases with regime rows at several scales, from the twin columns of W_1..W_4.

N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
Twin column of scale j: center M = N_j * w with M - 1, M + 1 both prime and M + 1 < F_j^2 (the window deep twins).
Regime row of base n at scale j: some member p of a twin column of scale j divides T^j(6n) - 1 or T^j(6n) + 1;
tested as T^j(6n) mod p in {1, p - 1}.
Q1/Q2: least base n >= 1 with rows at scales {1, 2} and {1, 2, 3} (direct search).
Q3: the CRT construction of H2: for every choice of one member per scale and one row residue of n mod that member,
the least positive base of the joined class; the minimum over all choices, compared with Q1/Q2.
"""
import sys

import numpy as np

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def is_prime(m):
    if m < 2:
        return False
    if m % 2 == 0:
        return m == 2
    f = 3
    while f * f <= m:
        if m % f == 0:
            return False
        f += 2
    return True


def N(j):
    return 6 * 3 ** j


def tjmod(x, j, p):
    x %= p
    for _ in range(j):
        x = (x * x * x - 3 * x) % p
    return x


S = 4
members = {}
for j in range(1, S + 1):
    n_, F = N(j), N(j) - 1
    cols = [n_ * w for w in range(1, F * F // n_ + 1) if n_ * w + 1 < F * F and is_prime(n_ * w - 1) and is_prime(n_ * w + 1)]
    members[j] = sorted({m for M in cols for m in (M - 1, M + 1)})
    pr(f"# scale {j}: F_j^2 = {F * F}; twin columns (centers) {len(cols)}: {cols}")

# row residues of n mod p (n in 0..p-1 with T^j(6n) = +-1 mod p)
res = {}
for j in range(1, S + 1):
    for p in members[j]:
        res[(j, p)] = [n for n in range(p) if tjmod(6 * n, j, p) in (1, p - 1)]
    pr(f"# scale {j}: row residues per member: {sorted({len(res[(j, p)]) for p in members[j]})} (2 * 3^j = {2 * 3 ** j})")


def rows(n, j):
    return [p for p in members[j] if tjmod(6 * n, j, p) in (1, p - 1)]


pr("# row profile of bases n = 1..60: members carrying a regime row at scales 1..4")
pr("n | scale 1 | scale 2 | scale 3 | scale 4")
for n in range(1, 61):
    pr(f"{n} | " + " | ".join(",".join(map(str, rows(n, j))) or "-" for j in range(1, S + 1)))

for target in ([1, 2], [1, 2, 3], [1, 2, 3, 4]):
    n = 1
    while not all(rows(n, j) for j in target):
        n += 1
    pr(f"# least base with rows at scales {target} (direct search): n = {n}; members "
       + "; ".join(f"j={j}: {rows(n, j)}" for j in target))


# Q3: CRT over every choice
def crt_min(target):
    classes = [(0, 1)]  # list of (residue, modulus) pairs, vectorized by grouping on modulus
    groups = {1: np.array([0], dtype=object)}
    for j in target:
        new = {}
        for m1, A in groups.items():
            for p in members[j]:
                if m1 % p == 0:
                    continue
                B = np.array(res[(j, p)], dtype=object)
                inv = pow(m1 % p, -1, p) if m1 > 1 else 0
                if m1 == 1:
                    C = B
                else:
                    t = ((B[None, :] - A[:, None]) % p) * inv % p
                    C = (A[:, None] + m1 * t).ravel()
                new.setdefault(m1 * p, []).append(C)
        groups = {m: np.concatenate(v) for m, v in new.items()}
    best = None
    for m, C in groups.items():
        Cp = [c if c > 0 else c + m for c in C.tolist()]
        mn = min(Cp)
        if best is None or mn < best:
            best = mn
    return best, sum(len(C) for C in groups.values())


for target in ([1, 2], [1, 2, 3]):
    b, cnt = crt_min(target)
    pr(f"# Q3: CRT construction over all member choices for scales {target}: {cnt} classes; least positive base {b}")
out.close()
