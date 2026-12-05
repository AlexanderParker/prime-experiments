"""Session 8 tests on R.8.1.3: record corrections (T1), load-bearing closures as members (T2),
shared rows across a run (T3), the covering condition of four stretches (T4)."""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
P = [int(x) for x in np.nonzero(sieve(31000))[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}
E = {}
with open("C:/dev/clean/work/R1/s6_census.txt") as f:
    for line in f:
        hh, e = map(int, line.split())
        E[hh] = e
EMPTY = [h for h in E if E[h] == 0 and h >= 7]


def s(h):
    return (h * h - 1) // 6


def frame_open(p):
    x = 6 * p + 1
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


def factor(n):
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


def isprime(n):
    return n > 1 and factor(n) == [n]


def strikers(p, lo, hi):
    x = 6 * p + 1
    return [k for k in P if lo <= k <= hi and x % k in (0, 1, 2)]


def load_bearing(h):
    out = []
    for p in range(s(h), s(NXT[h])):
        if frame_open(p):
            st = strikers(p, 11, h)
            if len(st) == 1:
                out.append((p, st[0]))
    return out


if which == "t1":
    single = [h for h in EMPTY if len(load_bearing(h)) == 1]
    print("empty stretches:", len(EMPTY), "; resting on exactly one load-bearing closure:", single)
    S = {23: [103, 107, 137], 41: [283], 233: [9067, 9203, 9277, 9413, 9433]}
    for k in (7, 11, 13):
        sets = {h: sorted({(6 * p + 1) % k for p in ps}) for h, ps in S.items()}
        common = set.intersection(*(set(v) for v in sets.values()))
        print(f"mod {k}: residue sets {sets}; common to all three: {sorted(common)}")

elif which == "t2":
    tot = 0
    viol = []
    composite_other = []
    shape = Counter()
    rows_sq = []
    for h in EMPTY:
        hp = NXT[h]
        for p, k in load_bearing(h):
            tot += 1
            mem = {"6p-1": 6 * p - 1, "p": p, "6p+1": 6 * p + 1}
            struck = [n for n, v in mem.items() if v % k == 0]
            assert len(struck) == 1
            name = struck[0]
            v = mem[name]
            m = v // k
            fm = factor(m)
            a = fm.count(k)
            rest = [q for q in fm if q != k]
            assert all(q >= hp for q in rest) and len(rest) <= 1, (h, p, k, fm)
            shape[(a, len(rest))] += 1
            others = {n: factor(w) for n, w in mem.items() if n != name}
            for n, fw in others.items():
                if len(fw) != 1:
                    composite_other.append((h, p, n, fw))
            ok = len(fm) == 1 and fm[0] > h
            if not ok:
                viol.append((h, p, k, name, v, fm, {n: w for n, w in mem.items() if n != name}))
            if a > 0:
                rows_sq.append((h, k))
            if h <= 277 or not ok:
                print(f"  stretch {h}: p={p} row {k} on {name} = {k} x {m} ({fm}); others "
                      + ", ".join(f"{n}={mem[n]} {fw}" for n, fw in others.items()))
    print("load-bearing closures:", tot)
    print("cofactor shapes (power of k in m, number of primes >= h'):", dict(shape))
    print("unstruck member composite:", composite_other)
    print("owner's prediction (m prime, m > h) fails at:", viol)
    print("k^2 | member at (h, k):", rows_sq)
    print("check k^2 < h' at those:", [(h, k, k * k < NXT[h]) for h, k in rows_sq])
    # cumulative member side
    side = Counter()
    for h in EMPTY:
        for p, k in load_bearing(h):
            x = 6 * p + 1
            side[{0: "6p+1", 1: "p", 2: "6p-1"}[x % k]] += 1
    print("struck member side:", dict(side))

elif which == "t3":
    for run in ([17, 19], [29, 31, 37], [227, 229]):
        lb = {h: load_bearing(h) for h in run}
        print(f"run {run}: load-bearing", {h: [(p, k) for p, k in v] for h, v in lb.items()})
        for a, b in zip(run, run[1:]):
            ka = {k for p, k in lb[a]}
            kb = {k for p, k in lb[b]}
            sh = sorted(ka & kb)
            print(f"  {a} -> {b}: shared rows {sh}")
            for k in sh:
                for p1, k1 in lb[a]:
                    for p2, k2 in lb[b]:
                        if k1 == k2 == k:
                            d = p2 - p1
                            t1, t2 = (6 * p1 + 1) % k, (6 * p2 + 1) % k
                            prod = (6 * d - 2) * (6 * d - 1) * (6 * d) * (6 * d + 1) * (6 * d + 2)
                            print(f"    row {k}: p {p1} -> {p2}, d = {d}, x mod k {t1} -> {t2},"
                                  f" 6d mod k = {6 * d % k} = t2 - t1 mod k: {(6 * d - (t2 - t1)) % k == 0};"
                                  f" C9 divides: {prod % k == 0}; d mod k = {d % k}")
        # non-neighbour pairs too
        allk = Counter(k for h in run for p, k in lb[h])
        print("  rows load-bearing more than once in the run:", {k: c for k, c in allk.items() if c > 1})

elif which == "t4":
    def islands(k):
        sq = {(c * c) % k for c in range(1, k)}
        return sq

    for h in (17, 19, 29):
        rows4 = [h]
        while len(rows4) < 4:
            rows4.append(NXT[rows4[-1]])
        h5 = NXT[rows4[-1]]
        J = (h5 * h5 - h * h) // 6
        print(f"=== four from {h}: rows {rows4}, offsets j in [0, {J}), x = {h}^2 + 6j; actual h^2 mod k:",
              {k: h * h % k for k in P if 11 <= k <= rows4[-1]})
        nfo = 0
        single_actual = []
        single_possible = []
        for j in range(J):
            x = h * h + 6 * j
            p = (x - 1) // 6
            if not frame_open(p):
                continue
            nfo += 1
            row = max(r for r in rows4 if r * r <= x)
            ks = [k for k in P if 11 <= k <= row]
            need = {k: sorted({(t - 6 * j) % k for t in (0, 1, 2)}) for k in ks}
            sq = {k: islands(k) for k in ks}
            possible = [k for k in ks if (k == h and 0 in need[k]) or
                        (k != h and any(r in sq[k] for r in need[k]))]
            actual = [k for k in ks if h * h % k in need[k]]
            if len(actual) == 1:
                single_actual.append((j, p, actual[0]))
            if len(possible) <= 1:
                single_possible.append((j, p, possible))
            print(f"  j={j:3d} p={p} x={x} stretch {row}: actual strikers {actual}; possible {len(possible)}"
                  f" of {len(ks)}; needed h^2 mod k: "
                  + "; ".join(f"{k}:{need[k]}" for k in ks[:6]) + (" ..." if len(ks) > 6 else ""))
        print(f"  frame-open offsets {nfo}; one actual striker: {single_actual};"
              f" at most one possible striker: {single_possible}")
