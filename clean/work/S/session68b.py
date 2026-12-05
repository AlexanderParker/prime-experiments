"""Session 68, follow-up on s68_rigid_{q}.npz: every tuple with a rigid point r0.
For each: class a, run end e, c* of the class, r0, the pins at r0, the strikes on the fixed columns r0 < x < e
(row, class, whether x - p is in E_r0, the nearest earlier column of E_r0 of the same row and class, and whether
that column is a pin), the 2m-th fixed column f_2m(a), and the session 66 gate (tuples with e = c*)."""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def strikes(p, h, u, x):
    return (x - u) % p in (0, h)


def cls(p, h, u, x):
    r = (x - u) % p
    return "A" if r == 0 else ("B" if r == h else None)


for q in [int(v) for v in sys.argv[1:]]:
    z = np.load(os.path.join(HERE, f"s68_rigid_{q}.npz"))
    K, F, H = z["K"], [int(v) for v in z["free"]], [int(v) for v in z["h"]]
    m = len(F)
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    cst = {C["a"]: C["cstar"] for C in d["classes"]}
    f2m = {a: [n for n in range(1, 200) if fixed(a, n)][2 * m - 1] for a in range(5)}
    print("=== 5..%d" % q, "c*", cst, "f_2m", f2m, "c* - f_2m", {a: cst[a] - f2m[a] for a in range(5)})
    s4 = Counter()
    rows = []
    for row in K:
        t = [int(v) for v in row[:m]]
        e, r0, a = int(row[m]), int(row[m + 1]), int(row[m + 2])
        E = [n for n in range(1, r0 + 1) if fixed(a, n)]
        st = [[x for x in E if strikes(F[j], H[j], t[j], x)] for j in range(m)]
        cnt = Counter(x for s in st for x in s)
        assert all(cnt[x] >= 1 for x in E)
        pins = [[x for x in st[j] if cnt[x] == 1] for j in range(m)]
        for j in range(m):
            assert {cls(F[j], H[j], t[j], x) for x in pins[j]} == {"A", "B"}
        after = []
        for x in range(r0 + 1, e):
            if not fixed(a, x):
                continue
            who = [j for j in range(m) if strikes(F[j], H[j], t[j], x)]
            assert who
            for j in who:
                c = cls(F[j], H[j], t[j], x)
                back = [y for y in st[j] if (x - y) % F[j] == 0]
                yb = max(back) if back else None
                s4["strikes"] += 1
                s4["x-p in E_r0 (same row, class)"] += (x - F[j]) in st[j]
                s4["some earlier same-class column in E_r0"] += yb is not None
                s4["nearest earlier one a pin"] += yb is not None and yb in pins[j]
                after.append((x, F[j], c, yb, yb in pins[j] if yb else None))
        assert not any(strikes(F[j], H[j], t[j], e) for j in range(m)) and fixed(a, e)
        rows.append(dict(a=a, t=t, e=e, r0=r0, cs=cst[a], npin=sum(len(p) for p in pins), nE=len(E),
                         pins={F[j]: pins[j] for j in range(m)}, after=after))
    print("tuples with a rigid point", len(rows), "S4", dict(s4))
    print("e = c*:", sum(r["e"] == r["cs"] for r in rows), "rigid points of those:",
          sorted(r["r0"] for r in rows if r["e"] == r["cs"]))
    print("c* - e:", dict(sorted(Counter(r["cs"] - r["e"] for r in rows).items())),
          "r0 / c*: min %.3f" % min(r["r0"] / r["cs"] for r in rows), "r0 range", min(r["r0"] for r in rows),
          max(r["r0"] for r in rows), "r0 - f_2m min", min(r["r0"] - f2m[r["a"]] for r in rows))
    print("pins / |E_r0|: min %.3f max %.3f" % (min(r["npin"] / r["nE"] for r in rows),
                                                 max(r["npin"] / r["nE"] for r in rows)))
    rows.sort(key=lambda r: -(r["e"] - r["r0"]))
    for r in rows[:4]:
        print(" a", r["a"], "tuple", r["t"], "r0", r["r0"], "e", r["e"], "c*", r["cs"], "e-r0", r["e"] - r["r0"],
              "pins", r["pins"])
        print("    strikes after r0 (x, row, class, nearest earlier same-class column in E_r0, pin?):", r["after"])
    # the row strikes on the columns after r0: how many rows per column
    pc = Counter()
    for r in rows:
        c = Counter(x for x, *_ in r["after"])
        for v in c.values():
            pc[v] += 1
    print("rows per struck column after r0:", dict(pc))
