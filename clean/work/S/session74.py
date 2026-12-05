"""Session 74: checks of statements at small q, and of the peaks already on disk (no new enumeration of tuples).

K1  C(q): floor((q+1)/6) + L2(z'') <= L2(q) and z'' < q, primes 7 <= q < 400 (z'' = largest prime <= sqrt(6 L2(q) + 1)).
K2  the descent at q = 7..31: the first aligned column of machine z'' in (t0, t0 + L2(z'')] is aligned for machine q.
K3  origins and heights of the top peaks in s70_peaks_{19,23,29}.json (gate: the origin reproduces e).
K4  q = 11: e(1) and e(-1).
J   q = 31, N = L2 = 115: at the phasings with S >= |U|, near-maximal phases of the rows above z, exact cover search.
"""
import json
import math
import os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))


def primes(n):
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


PR = primes(20000)


def rows(q):
    return [p for p in PR if 5 <= p <= q]


def L2(q):
    """least L with P (1 - d)^L < 2; exact (Fractions) for q <= 31, logs above with a near-integer guard"""
    R = rows(q)
    if q <= 31:
        P = math.prod(R)
        d = math.prod(Fraction(p - 2, p) for p in R)
        L, v = 0, Fraction(P)
        while v >= 2:
            L += 1
            v *= (1 - d)
        return L
    lnP = sum(math.log(p) for p in R)
    d = math.exp(sum(math.log1p(-2 / p) for p in R))
    x = (lnP - math.log(2)) / -math.log1p(-d)
    assert abs(x - round(x)) > 1e-7, ("near integer", q, x)
    return math.floor(x) + 1


def largest_prime_le(x):
    return max(p for p in PR if p <= x)


def aligned(R, x):
    return all((6 * x - 1) % p and (6 * x + 1) % p for p in R)


print("K1  C(q) for primes 7 <= q < 400")
bad = []
worst = None
for q in [p for p in PR if 7 <= p < 400]:
    L = L2(q)
    zp = math.isqrt(6 * L + 1)
    zpp = largest_prime_le(zp)
    t0 = (q + 1) // 6
    lhs = t0 + L2(zpp)
    ok = lhs <= L and zpp < q and zpp >= 5
    if not ok:
        bad.append(q)
    m = L - lhs
    if worst is None or m < worst[0]:
        worst = (m, q, L, zpp, L2(zpp), t0)
    if q <= 31 or q in (97, 199, 397):
        print(f"  q {q}: L2 {L}, z' {zp}, z'' {zpp}, L2(z'') {L2(zpp)}, t0 {t0}, t0 + L2(z'') {lhs}, margin {m}")
print(f"  exceptions {bad}; smallest margin {worst[0]} at q {worst[1]} (L2 {worst[2]}, z'' {worst[3]}, "
      f"L2(z'') {worst[4]}, t0 {worst[5]})")

print("K2  the descent at q = 7..31")
for q in [7, 11, 13, 17, 19, 23, 29, 31]:
    L = L2(q)
    zpp = largest_prime_le(math.isqrt(6 * L + 1))
    t0 = (q + 1) // 6
    n = next(n for n in range(t0 + 1, t0 + L2(zpp) + 1) if aligned(rows(zpp), n))
    nstar = next(n for n in range(1, L + 1) if aligned(rows(q), n))
    print(f"  q {q}: z'' {zpp}, window ({t0}, {t0 + L2(zpp)}], column {n} ({6 * n - 1}, {6 * n + 1}), "
          f"aligned for q {aligned(rows(q), n)}, n* {nstar}, L2 {L}")

print("K3  origins and heights of the top peaks on disk")
for q in (19, 23, 29):
    R = rows(q)
    free = [p for p in R if p >= 7]
    P = math.prod(R)
    pk = json.load(open(os.path.join(HERE, f"s70_peaks_{q}.json")))
    gate = 0
    hs = []
    for C in pk["classes"]:
        a = C["a"]
        for T in C["top"]:
            t, M = a % 5, 5
            for p, u in zip(free, T["t"]):
                ur = (-pow(6, -1, p)) % p
                r = (ur - u) % p
                while t % p != r:
                    t += M
                M *= p
            e = next(n for n in range(1, 10 * q) if aligned(R, t + n))
            if e != T["e"]:
                gate += 1
            h = min(t, P - t)
            hs.append((h / P, T["e"], 6 * h + 1 > (q + 1) ** 2, t, a))
    top = [x for x in hs if x[1] == max(y[1] for y in hs)]
    inwin = sum(1 for x in hs if not x[2])
    print(f"  q {q}: P {P}, tuples {len(hs)}, gate differences {gate}, in the window zone {inwin}, "
          f"h/P min {min(x[0] for x in hs):.4f} max {max(x[0] for x in hs):.4f}; "
          f"top e {top[0][1]}: origins {[x[3] for x in top]} (h/P {[round(x[0], 4) for x in top]})")
    buckets = [0] * 5
    for x in hs:
        buckets[min(4, int(x[0] * 10))] += 1
    print(f"    h/P by tenths of (0, 1/2): {buckets}")

print("K4  q = 11")
R = rows(11)
P = math.prod(R)
e1 = next(n for n in range(1, 50) if aligned(R, 1 + n))
em1 = next(n for n in range(1, 50) if aligned(R, -1 + n))
dist = lambda t: [min(t % p, p - t % p) for p in R]
print(f"  e(1) {e1}, e(-1) {em1}, distances t = 1 {dist(1)}, t = -1 {dist(-1)}")

print("J   q = 31, N = 115")
q, N = 31, L2(31)
z = math.isqrt(N)
small = [p for p in PR if 7 <= p <= z]
big = [p for p in PR if z < p <= q]
assert small == [7]
tally = {"hold": 0, "equal": 0, "over1": 0, "over": 0}
results = []
for a in range(5):
    E = [x for x in range(1, N + 1) if (x + a) % 5 not in (1, 4)]
    for u7 in range(7):
        U = [x for x in E if (x - u7) % 7 not in (0, pow(3, -1, 7))]
        idx = {x: i for i, x in enumerate(U)}
        full = (1 << len(U)) - 1
        masks = {}
        mx = {}
        for p in big:
            h = pow(3, -1, p)
            ms = []
            for v in range(p):
                m = 0
                for x in U:
                    if (x - v) % p in (0, h):
                        m |= 1 << idx[x]
                ms.append(m)
            masks[p] = ms
            mx[p] = max(bin(m).count("1") for m in ms)
        S = sum(mx.values())
        dlt = S - len(U)
        if dlt < 0:
            tally["hold"] += 1
            continue
        tally["equal" if dlt == 0 else ("over1" if dlt == 1 else "over")] += 1
        cand = {p: [(v, m) for v, m in enumerate(masks[p]) if bin(m).count("1") >= mx[p] - dlt] for p in big}
        order = sorted(big, key=lambda p: len(cand[p]))
        nodes = 0
        found = []

        def dfs(i, cov, ovl, chosen):
            global nodes
            nodes += 1
            if ovl > dlt:
                return
            if i == len(order):
                if cov == full:
                    found.append(dict(chosen))
                return
            p = order[i]
            for v, m in cand[p]:
                new = bin(m & ~cov).count("1")
                chosen[p] = v
                dfs(i + 1, cov | m, ovl + bin(m).count("1") - new, chosen)
                del chosen[p]

        dfs(0, 0, 0, {})
        # pair overlaps among near-maximal phases: for each pair of rows, does every choice of near-maximal
        # phases share a column of U?
        forced = []
        for i, p in enumerate(big):
            for p2 in big[i + 1:]:
                if all(m & m2 for _, m in cand[p] for _, m2 in cand[p2]):
                    forced.append((p, p2))
        results.append((a, u7, len(U), S, dlt, {p: len(cand[p]) for p in big}, nodes, len(found), forced))
print(f"  tally {tally}")
for r in results:
    print(f"  a {r[0]} u7 {r[1]}: |U| {r[2]}, S {r[3]}, S-|U| {r[4]}, near-max phases {r[5]}, nodes {r[6]}, "
          f"covers {r[7]}, pairs forced to share {r[8]}")
print(f"  phasings with S >= |U|: {len(results)}; covers found in total: {sum(r[7] for r in results)}")

print("K5  the least machine z for the descent")

for q in [7, 11, 13, 17, 19, 23, 29, 31, 97, 199, 397, 1009, 10007]:
    t0 = (q + 1) // 6
    Lq = L2(q)
    z = next(z for z in range(5, q + 1) if 6 * (t0 + L2(z)) + 1 < (z + 1) ** 2)
    ok2 = t0 + L2(z) <= Lq
    col = ""
    if q <= 31:
        n = next(n for n in range(t0 + 1, t0 + L2(z) + 1) if aligned(rows(z), n))
        nstar = next(n for n in range(1, Lq + 1) if aligned(rows(q), n))
        col = f", column {n}, aligned for q {aligned(rows(q), n)}, n* {nstar}"
    print(f"  q {q}: z_min {z}, z_min/sqrt(q) {z / math.sqrt(q):.2f}, L2(z_min) {L2(z)}, t0 {t0}, "
          f"t0 + L2(z_min) {t0 + L2(z)}, L2(q) {Lq}, (ii) {ok2}{col}")
