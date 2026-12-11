"""Session 124, part 3: the depth pair of a column.

For j = 1..4 and every column y > 0 with 3^j | y and 6y + 1 < F_j^2 (F_j = 6 * 3^j - 1): the members 1 - 6y (written by
its absolute value 6y - 1) and 1 + 6y, their full factorizations, depth(m) = min over primes p | m of v_3(p^2 - 1) - 1
(D3 formula), twin or not.
Exact check of D3 on every member (composite ones included): over all residues X mod m (X = 6n mod m runs over all
residues, 6 being a unit), m divides T^d(X) - 1 or T^d(X) + 1 for some X at d = depth(m), and at no level
depth(m) < L <= v_3(y) + 1.
Pre-registered (session124.md 1.4): depth(m) <= v_3(y); a prime member has depth v_3(y); a composite member has
depth < j and its least prime factor is below F_j; twin iff both depths >= j iff both depths = v_3(y).
"""
import sys

import numpy as np
from sympy import factorint

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


def depth_formula(fac):
    return min(v3(p * p - 1) for p in fac) - 1


def fstr(fac):
    return "*".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(fac.items()))


def brute_levels(m, top):
    """levels L in 0..top at which m divides T^L(X) -+ 1 for some residue X."""
    x = np.arange(m, dtype=np.int64)
    found = []
    for L in range(top + 1):
        if L > 0:
            x = ((x * x % m) * x - 3 * x) % m
        if np.any(x == 1) or np.any(x == m - 1):
            found.append(L)
    return found


bad = {"depth<=v3": 0, "prime=v3": 0, "comp<j": 0, "minfac<F": 0, "twin_iff": 0, "D3_brute": 0}
d4_stated = []
summary = {}
cache = {}
pr("# columns: j y v3(y) | 6y-1 = factorization, depth | 6y+1 = factorization, depth | twin | D3 brute levels ok")
for j in range(1, 5):
    F = 6 * 3 ** j - 1
    ys = [y for y in range(3 ** j, (F * F - 1) // 6 + 1, 3 ** j) if 6 * y + 1 < F * F]
    nt = 0
    pairs = {}
    for y in ys:
        vy = v3(y)
        row = []
        depths = []
        primes = []
        for m in (6 * y - 1, 6 * y + 1):
            fac = factorint(m)
            d = depth_formula(fac)
            isp = len(fac) == 1 and list(fac.values())[0] == 1
            depths.append(d)
            primes.append(isp)
            if d > vy:
                bad["depth<=v3"] += 1
            if isp and d != vy:
                bad["prime=v3"] += 1
            if not isp:
                if d >= j:
                    bad["comp<j"] += 1
                if min(fac) >= F:
                    bad["minfac<F"] += 1
            if m not in cache:
                cache[m] = brute_levels(m, vy + 1)
            lv = cache[m]
            ok = (d in lv) and all(L <= d for L in lv)
            if not ok:
                bad["D3_brute"] += 1
            row.append(f"{m} = {fstr(fac)}, depth {d}{'' if ok else ' [D3 check fails]'}")
        twin = primes[0] and primes[1]
        if twin != (depths[0] >= j and depths[1] >= j) or twin != (depths[0] == vy and depths[1] == vy):
            bad["twin_iff"] += 1
        if twin:
            nt += 1
            if vy > j:
                d4_stated.append((j, y, vy, depths))
        else:
            key = tuple(depths)
            pairs[key] = pairs.get(key, 0) + 1
        pr(j, y, vy, "|", row[0], "|", row[1], "|", "twin" if twin else "-")
    summary[j] = (len(ys), nt, pairs)
pr()
pr("# per j: columns, twin columns, and the depth pairs (depth(6y-1), depth(6y+1)) of the columns that are not twin")
for j, (nc, nt, pairs) in summary.items():
    pr(f"j = {j}: columns {nc}, twin {nt}; non-twin pairs: " +
       ", ".join(f"{k}: {v}" for k, v in sorted(pairs.items())))
    pr(f"   non-twin pairs with both entries >= j: {sum(v for k, v in pairs.items() if k[0] >= j and k[1] >= j)}")
pr()
pr("# exceptions to the pre-registered statements:", bad)
pr("# D4 as stated (twin iff both depths = j): twin columns with v_3(y) > j (both depths v_3(y) != j):")
for t in d4_stated:
    pr("  ", *t)
out.close()
