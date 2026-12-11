"""Session 123, part 3: exact check of the return law (LineSK84Return) and its consequences on the session-122 table.

1. For every prime 5 <= d < 3000 and every residue X mod d (the whole functional graph of T(x) = x^3 - 3x mod d):
   (e_d, P_d) from the construction: 3^e_d = the 3-part of d^2 - 1, P_d = totient of the 3-free part.
   Check: T^(e+P)(X) = T^e(X) for every X (r = 0 is enough with r >= 0 following by applying T; r = 1, 2 also run).
   Record: the least depth e' with T^(e')(X) on a cycle for every X, and the lcm of the cycle lengths P'.
   Predictions: e' <= e_d, P' | P_d, 0 exceptions.
2. On the session-122 table (n = 1..300, levels 1, 2): every slot factor d >= 5 (rows with t != 0) in the bin
   "above" has e_d >= k + 2; every factor with k >= e_d is a pin, below or none. 0 exceptions.
"""
import math
import sys

import numpy as np

out = open(sys.argv[2], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def primes_below(N):
    s = bytearray([1]) * N
    s[0] = s[1] = 0
    for i in range(2, int(N ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(N) if s[i]]


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


def totient(m):
    r, x, p = m, m, 2
    while p * p <= x:
        if x % p == 0:
            while x % p == 0:
                x //= p
            r -= r // p
        p += 1
    if x > 1:
        r -= r // x
    return r


def compose_pow(f, m):
    """the array of f^m (functional power), by squaring."""
    res = np.arange(len(f), dtype=np.int64)
    g = f.copy()
    while m:
        if m & 1:
            res = g[res]
        g = g[g]
        m >>= 1
    return res


bad = 0
worst = []
rows = []
for d in primes_below(3000):
    if d < 5:
        continue
    x = np.arange(d, dtype=np.int64)
    f = (x * x % d * x - 3 * x) % d
    M = d * d - 1
    e = v3(M)
    Mp = M // 3 ** e
    P = totient(Mp)
    fe = compose_pow(f, e)
    for r in range(3):
        fer = compose_pow(f, e + r)
        if not np.array_equal(compose_pow(f, P)[fer], fer):
            bad += 1
    # least depth e' and lcm of cycle lengths
    cyc = compose_pow(f, 4096)          # every point after >= d steps is on a cycle
    oncyc = np.zeros(d, dtype=bool)
    oncyc[np.unique(cyc)] = True
    ep, cur = 0, x.copy()
    while not oncyc[cur].all():
        cur = f[cur]
        ep += 1
    seen = np.zeros(d, dtype=bool)
    L = 1
    for c in np.nonzero(oncyc)[0]:
        if seen[c]:
            continue
        ln, y = 0, c
        while True:
            seen[y] = True
            y = f[y]
            ln += 1
            if y == c:
                break
        L = L * ln // math.gcd(L, ln)
    if ep > e or P % L != 0:
        bad += 1
    rows.append((d, e, P, ep, L))
pr(f"part 1: primes 5 <= d < 3000: {len(rows)}; exceptions to the return law (r = 0, 1, 2), to e' <= e_d and to "
   f"P' | P_d: {bad}")
pr(f"   e' = e_d at {sum(1 for r in rows if r[3] == r[1])} primes; e' < e_d at {sum(1 for r in rows if r[3] < r[1])}")
pr(f"   P' = P_d at {sum(1 for r in rows if r[4] == r[2])} primes; P' a proper divisor at "
   f"{sum(1 for r in rows if r[4] != r[2])}")


def ordpm(a, m):
    """least P >= 1 with a^P = +-1 mod m (m >= 1)."""
    if m <= 2:
        return 1
    y, P = a % m, 1
    while y not in (1, m - 1):
        y = y * a % m
        P += 1
    return P


def free3(m):
    while m % 3 == 0:
        m //= 3
    return m


badf = 0
for i, (d, e, P, ep, L) in enumerate(rows):
    A, B = free3(d - 1), free3(d + 1)
    oa, ob = ordpm(3, A), ordpm(3, B)
    Pf = oa * ob // math.gcd(oa, ob)
    if Pf != L:
        badf += 1
    rows[i] = (d, e, P, ep, L, Pf)
pr(f"   closed form for the least period: P' = lcm(ord+-(3 mod A), ord+-(3 mod B)), A, B the 3-free parts of d - 1, "
   f"d + 1, ord+- the least P with 3^P = +-1: exceptions {badf}")
pr("   table, every prime: d  e_d  P_d  e'(least depth)  P'(lcm of cycle lengths)  P'(closed form)")
for r in rows:
    pr("  ", *r)

# part 2: the table
sys.path.insert(0, ".")
facs = 0
bad2 = 0
above = []
deep = 0
for line in open(sys.argv[1], encoding="utf-8"):
    if line.startswith("# ---------------- totals"):
        break
    if not line[:1].isdigit():
        continue
    f_ = line.split()
    n, tw, k, side = int(f_[0]), f_[1] == "T", int(f_[2]), f_[3]
    c = int(f_[9])
    if c == 1:
        continue
    for part in f_[12].split("*"):
        d = int(part.split("^")[0])
        if d < 5 or (tw and d in (6 * n - 1, 6 * n + 1)):
            continue
        facs += 1
        ed = v3(d * d - 1)
        X = 6 * n % d
        # place
        if (X * X - 4) % d == 0:
            kind, j = "pin", None
        else:
            kind, j, y = "none", None, X
            for jj in range(0, max(ed, 1)):
                if jj > 0:
                    y = (y ** 3 - 3 * y) % d
                if y in (1, d - 1):
                    kind, j = "lev", jj
                    break
        if kind == "lev" and j > k:
            above.append((n, k, d, j, ed))
            if ed < k + 2:
                bad2 += 1
        if k >= ed:
            deep += 1
            if kind == "lev" and j >= k:
                bad2 += 1
pr()
pr(f"part 2: slot factors {facs}; factors with k >= e_d: {deep}; exceptions (above with e_d < k + 2, or k >= e_d and "
   f"a row at a level >= k): {bad2}")
pr("   every factor in the above bin: n k d level e_d")
for a in above:
    pr("  ", *a)
out.close()
