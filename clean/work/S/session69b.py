"""Session 69, Part 2: every tuple with e >= c* - 2 in its class, on 5..19, 5..23, 5..29, by a cover search.
Cover search: the first fixed column x < c* - 2 not struck by the placed rows; the lowest unplaced row j that
strikes x is placed on one of its two phases at x (x or x - h mod p), the lower unplaced rows are barred from
both phases at x.  Every covering tuple is reached once.  The unplaced rows at a full cover take every phase not
barred.
Per tuple: run end e, rigid point r0 (or none).  Per non-rigid tuple, over E = the fixed columns below e: every row
whose pins all lie in one class (no pins: both), its neighbour phase (u - h if all pins are class A, u + h if all
are class B), the neighbour's run end e', and whether the neighbour strikes e.
Gates: the count per class against the alive count of session 65 at the first fixed column >= c* - 2; the count
with e = c* against the alive count at c*; the rigid tuples against s68_rigid_{q}.npz."""
import itertools
import json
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


def run_end(F, H, a, t):
    x = 1
    while True:
        if fixed(a, x) and not any(cls(F[j], H[j], t[j], x) for j in range(len(F))):
            return x
        x += 1


def covers(F, H, X):
    m = len(F)
    asg = [None] * m
    forb = [set() for _ in range(m)]
    out = []

    def struck(x):
        return any(asg[j] is not None and cls(F[j], H[j], asg[j], x) for j in range(m))

    def dfs(k0):
        k = k0
        while k < len(X) and struck(X[k]):
            k += 1
        if k == len(X):
            free = [j for j in range(m) if asg[j] is None]
            opts = [[v for v in range(F[j]) if v not in forb[j]] for j in free]
            for combo in itertools.product(*opts):
                t = list(asg)
                for j, v in zip(free, combo):
                    t[j] = v
                out.append(tuple(t))
            return
        x = X[k]
        added = []
        for j in range(m):
            if asg[j] is not None:
                continue
            ph = {x % F[j], (x - H[j]) % F[j]}
            for v in sorted(ph - forb[j]):
                asg[j] = v
                dfs(k + 1)
                asg[j] = None
            new = ph - forb[j]
            forb[j] |= new
            added.append((j, new))
        for j, new in added:
            forb[j] -= new

    dfs(0)
    return out


def analyse(F, H, a, t):
    m = len(F)
    e = run_end(F, H, a, t)
    E = [x for x in range(1, e) if fixed(a, x)]
    flags = set()
    r0 = None
    pins = [[] for _ in range(m)]
    for x in E:
        w = [j for j in range(m) if cls(F[j], H[j], t[j], x)]
        if len(w) == 1:
            j = w[0]
            c = cls(F[j], H[j], t[j], x)
            pins[j].append((x, c))
            flags.add((j, c))
        if r0 is None and len(flags) == 2 * m:
            r0 = x
    return e, r0, pins


def run(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    z = np.load(os.path.join(HERE, f"s68_rigid_{q}.npz"))
    npz = {(int(r[m + 2]), tuple(int(v) for v in r[:m])): (int(r[m]), int(r[m + 1])) for r in z["K"]}
    print("=== 5..%d" % q, "free", F, "h", H)
    tot = Counter()
    ex = []
    big = []
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        L = cs - 2
        X = [x for x in range(1, L) if fixed(a, x)]
        T = covers(F, H, X)
        assert len(set(T)) == len(T)
        g1 = next(r["alive"] for r in C["cols"] if r["c"] >= L)
        g2 = next(r["alive"] for r in C["cols"] if r["c"] == cs)
        res = [(t,) + analyse(F, H, a, t) for t in T]
        ncs = sum(1 for r in res if r[1] == cs)
        rig = {(a, r[0]): (r[1], r[2]) for r in res if r[2] is not None}
        want = {k: v for k, v in npz.items() if k[0] == a and v[0] >= L}
        print("class", a, "c*", cs, "tuples e >= c*-2:", len(T), "(gate", g1, ")", "e = c*:", ncs, "(gate", g2, ")",
              "rigid match npz:", rig == want, len(rig), "max e", max(r[1] for r in res))
        assert len(T) == g1 and ncs == g2 and rig == want and max(r[1] for r in res) == cs
        for t, e, r0, pins in res:
            de = cs - e
            kind = "rigid" if r0 is not None else "nonrigid"
            tot[(de, kind)] += 1
            if r0 is not None:
                continue
            nrow = 0
            for j in range(m):
                cl = {c for _, c in pins[j]}
                if len(cl) == 2:
                    continue
                nrow += 1
                moves = []
                if "B" not in cl:
                    moves.append(("A", (t[j] - H[j]) % F[j], (t[j] - H[j]) % F[j]))
                if "A" not in cl:
                    moves.append(("B", (t[j] + H[j]) % F[j], (t[j] + 2 * H[j]) % F[j]))
                for lab, u2, newres in moves:
                    t2 = list(t)
                    t2[j] = u2
                    e2 = run_end(F, H, a, t2)
                    hits_e = cls(F[j], H[j], u2, e) is not None
                    assert hits_e == ((e - newres) % F[j] == 0)
                    tot[("move", de, "pins" if pins[j] else "nopins", "e'-e", e2 - e)] += 1
                    if e2 < e:
                        ex.append((a, t, F[j], lab, e, e2))
                    if e2 > e:
                        big.append((a, t, F[j], lab, len(pins[j]), e, e2, cs, t2))
            tot[("onerows", de, nrow)] += 1
            assert nrow >= 1
    for k in sorted(tot, key=str):
        print("  ", k, tot[k])
    print("N1 exceptions (e' < e):", len(ex), ex[:5])
    print("neighbours with e' > e:", len(big))
    for b in big[:12]:
        print("   a", b[0], "t", b[1], "row", b[2], "pins in class", b[3], "#pins", b[4], "e", b[5], "-> e'", b[6],
              "c*", b[7], "neighbour", b[8])


if __name__ == "__main__":
    for q in [int(v) for v in sys.argv[1:]]:
        run(q)
