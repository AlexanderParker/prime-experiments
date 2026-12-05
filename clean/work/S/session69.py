"""Session 69, Part 1, on s68_rigid_{q}.npz (every tuple with a rigid point r0; no new enumeration).
A  = struck fixed columns x with r0 < x < e.
D  = |E_r0| minus the pins (columns of E_r0 struck by two or more rows).
R2 = rows p whose two classes both have a strike in E_r0 at a fixed column y with r0 - p < y <= r0.
T1: A <= D.  T2: A <= R2.  Exceptions and the largest A listed with both sides."""
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def cls(p, h, u, x):
    r = (x - u) % p
    return "A" if r == 0 else ("B" if r == h else None)


for q in [int(v) for v in sys.argv[1:]]:
    z = np.load(os.path.join(HERE, f"s68_rigid_{q}.npz"))
    K, F, H = z["K"], [int(v) for v in z["free"]], [int(v) for v in z["h"]]
    m = len(F)
    rec = []
    for row in K:
        t = [int(v) for v in row[:m]]
        e, r0, a = int(row[m]), int(row[m + 1]), int(row[m + 2])
        E = [n for n in range(1, r0 + 1) if fixed(a, n)]
        who = {x: [(F[j], cls(F[j], H[j], t[j], x)) for j in range(m) if cls(F[j], H[j], t[j], x)] for x in E}
        multi = {x: w for x, w in who.items() if len(w) >= 2}
        after = {x: [(F[j], cls(F[j], H[j], t[j], x)) for j in range(m) if cls(F[j], H[j], t[j], x)]
                 for x in range(r0 + 1, e) if fixed(a, x)}
        A = len(after)
        D = len(multi)
        r2 = []
        for j in range(m):
            p = F[j]
            last = {}
            for x in E:
                c = cls(p, H[j], t[j], x)
                if c and x > r0 - p:
                    last[c] = x
            if len(last) == 2:
                r2.append((p, last["A"], last["B"]))
        rec.append(dict(a=a, t=t, e=e, r0=r0, A=A, D=D, R2=len(r2), r2=r2, after=after, multi=multi, nE=len(E)))
    print("=== 5..%d" % q, "tuples", len(rec))
    # the T2 map, step 2: distinct striking rows for the struck columns after r0; step 3: rows landing in R2
    import itertools as it
    sdr = sum(1 for r in rec if any(len(set(c)) == len(c) for c in it.product(*[[p for p, _ in w]
                                                                                for w in r["after"].values()])))
    inr2 = sum(1 for r in rec if any(len(set(c)) == len(c) for c in it.product(
        *[[p for p, _ in w if p in {s[0] for s in r["r2"]}] for w in r["after"].values()])))
    print("step 2 (distinct striking rows exist):", sdr, "of", len(rec),
          "step 3 (distinct striking rows inside R2):", inr2, "of", len(rec),
          "with A >= 1:", sum(1 for r in rec if r["A"] >= 1))
    t1 = [r for r in rec if r["A"] > r["D"]]
    t2 = [r for r in rec if r["A"] > r["R2"]]
    print("T1 exceptions", len(t1), "T2 exceptions", len(t2))
    print("A", dict(sorted(Counter(r["A"] for r in rec).items())), "D", dict(sorted(Counter(r["D"] for r in rec).items())),
          "R2", dict(sorted(Counter(r["R2"] for r in rec).items())))
    print("D - A", dict(sorted(Counter(r["D"] - r["A"] for r in rec).items())),
          "R2 - A", dict(sorted(Counter(r["R2"] - r["A"] for r in rec).items())))
    print("(A, D) pairs", dict(sorted(Counter((r["A"], r["D"]) for r in rec).items())))
    print("(A, R2) pairs", dict(sorted(Counter((r["A"], r["R2"]) for r in rec).items())))
    show = sorted(rec, key=lambda r: (-r["A"], r["D"]))[:3]
    seen = set()
    for r in t1 + t2 + show:
        k = (r["a"], tuple(r["t"]))
        if k in seen:
            continue
        seen.add(k)
        print(" a", r["a"], r["t"], "r0", r["r0"], "e", r["e"], "|E|", r["nE"], "A", r["A"], "D", r["D"], "R2", r["R2"],
              "T1" if r["A"] > r["D"] else "", "T2" if r["A"] > r["R2"] else "")
        print("    after r0:", r["after"])
        print("    multiply struck in E_r0:", r["multi"])
        print("    R2 rows (p, last A, last B):", r["r2"])
