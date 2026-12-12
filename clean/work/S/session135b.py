"""Session 135: the twin sink of the reach graph.

A column x has members 1 - 6x and 1 + 6x. A strike step goes from x (or from -x) to the column z of a prime p >= 5
dividing a member, p a proper factor of that member (the column of a prime member itself is x or -x). The column of p
is z with 1 - 6z = p (p = 1 mod 6) or 1 - 6z = -p (p = 5 mod 6). A twin column has both members prime.

Checks (pre-registered in session135.md section 4):
  C1  every column 1 <= x <= 20000 reaches a twin column (0 exceptions predicted);
  C2  depth distribution (least number of strike steps to a twin column);
  C3  leg trees of bases n = 1..10, levels k = 1, 2, legs factored completely;
  C4  the least-gear descent from the leg columns.
"""
import sys
from functools import lru_cache
from sympy import factorint, isprime

sys.setrecursionlimit(10000)

XMAX = 20000
SMAX = 6 * XMAX + 2
spf = list(range(SMAX + 1))
i = 2
while i * i <= SMAX:
    if spf[i] == i:
        for j in range(i * i, SMAX + 1, i):
            if spf[j] == j:
                spf[j] = i
    i += 1


def primes_of(n):
    n = abs(n)
    if n <= SMAX:
        out = set()
        while n > 1:
            p = spf[n]
            out.add(p)
            while n % p == 0:
                n //= p
        return out
    return set(factorint(n).keys())


def is_prime(n):
    n = abs(n)
    if n <= SMAX:
        return n > 1 and spf[n] == n
    return isprime(n)


def col(p):
    return (1 - p) // 6 if p % 6 == 1 else (1 + p) // 6


def twin(x):
    return x != 0 and is_prime(1 - 6 * x) and is_prime(1 + 6 * x)


def steps(x):
    out = set()
    for mem in (1 - 6 * x, 1 + 6 * x):
        a = abs(mem)
        for p in primes_of(a):
            if p >= 5 and p != a:
                out.add(col(p))
    return out


@lru_cache(maxsize=None)
def depth(ax):
    x = ax
    if twin(x):
        return 0
    st = steps(x)
    if not st:
        return None  # refutation of S1
    best = None
    for z in st:
        assert abs(z) < abs(x)
        d = depth(abs(z))
        if d is not None and (best is None or d + 1 < best):
            best = d + 1
    return best


def least_descent(x):
    path = [x]
    while not twin(x):
        cands = []
        for mem in (1 - 6 * x, 1 + 6 * x):
            a = abs(mem)
            for p in primes_of(a):
                if p >= 5 and p != a:
                    cands.append(p)
        p = min(cands)
        x = col(p)
        path.append(x)
    return path


def T(x):
    return x ** 3 - 3 * x


def fmt(n):
    f = factorint(abs(n))
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items())) or "1"


print("# Session 135: twin sinks of the reach graph")
print()
print("## C1, C2: columns 1 <= x <= %d" % XMAX)
dist = {}
fails = []
for x in range(1, XMAX + 1):
    d = depth(x)
    if d is None:
        fails.append(x)
    else:
        dist.setdefault(d, []).append(x)
print("columns with no twin sink (refutes S1):", len(fails), fails[:50])
print()
print("| depth | columns | first column |")
print("|---|---|---|")
for d in sorted(dist):
    print(f"| {d} | {len(dist[d])} | {dist[d][0]} |")
maxd = max(dist)
print()
print("largest depth:", maxd)
for d in sorted(dist):
    if d >= 4:
        print(f"columns at depth {d} ({len(dist[d])}):")
        row = dist[d]
        for s in range(0, len(row), 20):
            print("  " + " ".join(str(v) for v in row[s:s + 20]))
print()
print("one walk for each column at the largest depth (column: members; step to the column of p):")
for x in dist[maxd]:
    path = [x]
    cur = x
    while not twin(cur):
        best = None
        for z in steps(cur):
            if depth(abs(z)) == depth(abs(cur)) - 1:
                best = z
                break
        cur = best
        path.append(cur)
    desc = " -> ".join(f"{c} ({1 - 6 * c}, {1 + 6 * c})" for c in path)
    print(" ", desc)

print()
print("## Strike check (S4): every strike q^2 <= |member| gives a step to a column of smaller size")
bad = 0
nstr = 0
for x in range(1, XMAX + 1):
    for mem in (1 - 6 * x, 1 + 6 * x):
        a = abs(mem)
        for p in primes_of(a):
            if p >= 5 and p * p <= a:
                nstr += 1
                z = col(p)
                if not (abs(1 - 6 * z) == p and abs(z) < abs(x)):
                    bad += 1
print("strikes:", nstr, "exceptions:", bad)

print()
print("## C3, C4: leg trees of bases n = 1..10, levels k = 1, 2 (legs factored completely, no cap)")
print()
rows = []
for k in (1, 2):
    Fk = 6 * 3 ** k - 1
    for n in range(1, 11):
        X = 6 * n
        Y = X
        for _ in range(k):
            Y = T(Y)
        m = Y // 6
        legL, legR = Y - 1, Y + 1
        pl, pr = set(factorint(legL)), set(factorint(legR))
        # depth from the leg column
        if is_prime(legL) and is_prime(legR):
            dm = 0
        else:
            ds = []
            for p in pl | pr:
                if p >= 5 and p not in (legL, legR):
                    dz = depth(abs(col(p)))
                    ds.append(dz + 1)
            dm = min(ds)
        sinks1 = []
        floor_bad = 0
        for leg, ps in (("L", pl), ("R", pr)):
            for p in sorted(ps):
                if p >= 5 and twin(col(p)):
                    z = col(p)
                    partner = abs(1 + 6 * z) if abs(1 - 6 * z) == p else abs(1 - 6 * z)
                    sinks1.append(f"{leg}:{p}/{partner}")
                    if p < Fk:
                        floor_bad += 1
        path = least_descent(m)
        rows.append((k, n, Y, legL, legR, dm, sinks1, floor_bad, path))
        print(f"k={k} n={n} Y={Y} F_k={Fk}")
        print(f"  Y - 1 = {fmt(legL)}")
        print(f"  Y + 1 = {fmt(legR)}")
        print(f"  depth from the leg column: {dm}")
        print(f"  twin columns one step from the leg column (leg:member/partner): {sinks1 if sinks1 else 'none'}"
              f"  members below F_k: {floor_bad}")
        print("  least-gear descent: " + " -> ".join(f"{c} ({1 - 6 * c}, {1 + 6 * c})" for c in path))
print()
print("| k | n | depth | twin columns one step (count) | least-gear sink y | sink members |")
print("|---|---|---|---|---|---|")
small = 0
for (k, n, Y, a, b, dm, s1, fb, path) in rows:
    y = path[-1]
    if abs(y) <= 3:
        small += 1
    print(f"| {k} | {n} | {dm} | {len(s1)} | {y} | {abs(1 - 6 * y)}, {abs(1 + 6 * y)} |")
print()
print("C3 (i) leg trees with a twin column:", sum(1 for r in rows if r[5] is not None), "of", len(rows))
print("C3 (ii) twin columns one step from a leg with a member below F_k:", sum(r[7] for r in rows))
print("C3 (iii) leg columns at depth >= 3:", sum(1 for r in rows if r[5] >= 3), "; largest depth:",
      max(r[5] for r in rows))
print("C4 least-gear descents ending at |y| <= 3:", small, "of", len(rows))
