"""Session 19: chain law R2 check (T1); the twin stretch as a segment (T2)."""
import json
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(40000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}
PI = np.cumsum(ISP.astype(np.int64))


def is_prime(n):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


if which == "t1":
    bad = bad_count = 0
    for q in range(16, 20001):
        r = math.isqrt(q)
        h = next(p for p in P if p * p > q)
        if NXT[h] > q:
            bad += 1
        direct = sum(1 for g in P if g * g > q and g <= q and NXT[g] <= q)
        formula = int(PI[q] - PI[r]) - 1
        bad_count += direct != formula
    print(f"q in [16, 20000]: h' > q at {bad}; stretch count != pi(q) - pi(sqrt q) - 1 at {bad_count}")
    for q in (29, 100, 1000, 10000, 20000):
        print(f"   q = {q}: stretches {int(PI[q] - PI[math.isqrt(q)]) - 1}")

if which == "t2":
    out = {}
    bad_split = bad_list = bad_bound = 0
    small = [p for p in P if p >= 5]
    for h in [p for p in P if 5 <= p <= 30000]:
        hp = NXT[h]
        c0 = (h * h - 1) // 6
        L = (hp * hp - h * h) // 6
        x = (6 * (c0 + np.arange(L, dtype=np.int64)) + 1)
        rough = np.ones(L, dtype=bool)
        h2 = h * h
        for k in small:
            if k >= h:
                break
            inv6 = pow(6, -1, k)
            rough[((-h2) * inv6) % k::k] = False
            rough[((2 - h2) * inv6) % k::k] = False
        A = np.nonzero(rough)[0]
        xa = x[A]
        prod = (xa % h == 0) | ((xa - 2) % h == 0)
        T = int((~prod).sum())
        Pd = sorted(int(v) for v in xa[prod])
        # product list from m
        Pm = []
        for m in P:
            if m < h:
                continue
            if m * h >= hp * hp:
                break
            hm = h * m
            col = hm if hm % 6 == 1 else hm + 2
            if not (h * h <= col < hp * hp):
                continue
            partner = hm - 2 if hm % 6 == 1 else hm + 2
            if is_prime(partner):
                Pm.append(col)
        bad_list += sorted(Pm) != Pd
        bound = int(PI[(hp * hp - 1) // h] - PI[h - 1])
        bad_bound += len(Pd) > bound
        # twins check by primality on a sample of columns (all for h < 3000)
        if h < 3000:
            tw = sum(1 for v in xa[~prod] if is_prime(int(v)) and is_prime(int(v) - 2))
            bad_split += tw != T
        anat = []
        for col in Pd:
            if col % h == 0:
                anat.append((col, "x = 6c+1", col // h))
            else:
                anat.append((col, "x - 2 = 6c-1", (col - 2) // h))
        out[h] = {"A": len(A), "T": T, "P": len(Pd), "bound": bound, "L": L, "anat": anat}
    json.dump(out, open("C:/dev/clean/work/R1/s19_segment.json", "w"))
    print(f"mismatches: product list {bad_list}; twin count (h < 3000) {bad_split}; bound {bad_bound}")
    Ps = Counter(v["P"] for v in out.values())
    print("|P(h)| distribution:", dict(sorted(Ps.items())), "; mean", round(sum(v["P"] for v in out.values()) / len(out), 3))
    print("T(h) >= 1 everywhere:", all(v["T"] >= 1 for v in out.values()))
    lo = sorted(out.items(), key=lambda t: t[1]["T"])[:8]
    print("fewest twins:", [(h, v["T"], v["A"], v["P"]) for h, v in lo])
    lo2 = sorted(out.items(), key=lambda t: t[1]["T"] / t[1]["A"])[:8]
    print("smallest share T/|A|:", [(h, v["T"], v["A"], v["P"], round(v["T"] / v["A"], 3)) for h, v in lo2])
    big = [(h, v) for h, v in out.items() if h >= 1000]
    mn = min(big, key=lambda t: t[1]["T"])
    print("h >= 1000, fewest twins:", mn[0], mn[1]["T"], mn[1]["A"], mn[1]["P"])
    mx = max(out.items(), key=lambda t: t[1]["P"])
    print("largest |P(h)|:", mx[0], mx[1]["P"], mx[1]["anat"], "bound", mx[1]["bound"])
    print("share of A struck by row h, by band:", {b: round(sum(v["P"] for h, v in out.items() if b <= h < b * 10) /
                                                         sum(v["A"] for h, v in out.items() if b <= h < b * 10), 5)
                                                     for b in (5, 50, 500, 5000)})
