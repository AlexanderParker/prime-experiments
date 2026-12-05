"""Session 70, Part 2: every peak on 5..19, 5..23, 5..29 by a cover search from the pins.
Cover search over the fixed columns up to c* of the class: at the first fixed column x not struck by the placed
rows, the lowest unplaced row striking x is placed on a phase at x (x or x - h mod p), the lower unplaced rows are
barred at x.  A row never placed has no pin, so only covers placing every row can be peaks; the search stops
there; the end e is the next uncovered fixed column.
Peak test (reduction of section 1): every row has a pin over E = the fixed columns below e, and every row pinned in
one class only has its new residue (u - h for class A pins, u + 2h for class B pins) off e mod p.
Gate (c) on 5..19: every cover's verdict against the definition, every phase of every row moved onto e.
Output: printed tables; s70_peaks_{q}.json with the counts and the peaks at e = c* and c* - 2 (pins per row)."""
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def run_class(F, H, a, cs, brute):
    m = len(F)
    X = [x for x in range(1, cs + 1) if fixed(a, x)]
    nX = len(X)
    MA = [[sum(1 << k for k, x in enumerate(X) if (x - u) % p == 0) for u in range(p)] for p in F]
    MB = [[sum(1 << k for k, x in enumerate(X) if (x - u) % p == H[j]) for u in range(p)] for j, p in enumerate(F)]
    M = [[MA[j][u] | MB[j][u] for u in range(F[j])] for j in range(m)]
    full = (1 << nX) - 1
    asg = [None] * m
    forb = [set() for _ in range(m)]
    out = []
    stats = Counter()

    def leaf(cov):
        unc = full & ~cov
        assert unc, "a tuple strikes every fixed column up to c*"
        k = (unc & -unc).bit_length() - 1
        e = X[k]
        below = (1 << k) - 1
        t = list(asg)
        masks = [M[j][t[j]] & below for j in range(m)]
        once = 0
        twice = 0
        for mk in masks:
            twice |= once & mk
            once |= mk
        pin1 = once & ~twice
        kinds = []
        peak = True
        npin = []
        for j in range(m):
            pa = MA[j][t[j]] & pin1
            pb = MB[j][t[j]] & pin1
            npin.append((pa, pb))
            if pa and pb:
                kinds.append("AB")
            elif pa:
                kinds.append("A")
                if (e - (t[j] - H[j])) % F[j] == 0:
                    peak = False
            elif pb:
                kinds.append("B")
                if (e - (t[j] + 2 * H[j])) % F[j] == 0:
                    peak = False
            else:
                kinds.append("-")
                peak = False
        if brute:
            # the definition: no row on any phase striking e keeps E struck
            others = [0] * m
            for j in range(m):
                o = 0
                for i in range(m):
                    if i != j:
                        o |= masks[i]
                others[j] = o
            pk = True
            for j in range(m):
                for v in range(F[j]):
                    if (e - v) % F[j] in (0, H[j]) and ((M[j][v] | others[j]) & below) == below:
                        pk = False
            assert pk == peak, (t, e)
            stats["brute checked"] += 1
        stats["covers"] += 1
        if peak:
            out.append((tuple(t), e, tuple(kinds), npin))

    def dfs(cov):
        unc = full & ~cov
        k = (unc & -unc).bit_length() - 1
        if all(v is not None for v in asg):
            leaf(cov)
            return
        x = X[k]
        added = []
        for j in range(m):
            if asg[j] is not None:
                continue
            ph = {x % F[j], (x - H[j]) % F[j]}
            for v in sorted(ph - forb[j]):
                asg[j] = v
                dfs(cov | M[j][v])
                asg[j] = None
            new = ph - forb[j]
            forb[j] |= new
            added.append((j, new))
        for j, new in added:
            forb[j] -= new

    dfs(0)
    return X, out, stats


def run(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    z = np.load(os.path.join(HERE, f"s68_rigid_{q}.npz"))
    npz = Counter(int(r[m + 2]) for r in z["K"])
    print("=== 5..%d" % q, "free", F, "h", H, flush=True)
    rec = {"q": q, "classes": []}
    tot_peaks = 0
    tot_rigid = 0
    allk = Counter()
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        X, P, st = run_class(F, H, a, cs, brute=(q == 19))
        per_e = Counter(e for _, e, _, _ in P)
        rig = [p for p in P if all(k == "AB" for k in p[2])]
        kof = lambda p: sum(1 for k in p[2] if k in ("A", "B"))
        kh = Counter(kof(p) for p in P)
        allk.update(kh)
        tot_peaks += len(P)
        tot_rigid += len(rig)
        at_cs = [p for p in P if p[1] == cs]
        fm1 = X[m]
        print("class", a, "c*", cs, "covers", st["covers"], "brute", st.get("brute checked", 0), "peaks", len(P),
              "rigid", len(rig), "(npz", npz[a], ")", "at c*", len(at_cs), "(alive at c*", len(C["tuples"]), ")",
              "least e", min(per_e), "f_{m+1}", fm1, "sec %.0f" % (time.time() - T0), flush=True)
        assert len(rig) == npz[a] and len(at_cs) == len(C["tuples"])
        assert {p[0] for p in at_cs} == {tuple(T["phases"]) for T in C["tuples"]}
        print("   peaks per e:", dict(sorted(per_e.items())))
        print("   k (rows pinned in one class only):", dict(sorted(kh.items())))
        e_lo = min(per_e)
        lo = [p for p in P if p[1] == e_lo]
        print("   at the least e", e_lo, "k:", dict(Counter(kof(p) for p in lo)),
              "pins per row:", dict(Counter(tuple(bin(pa | pb).count("1") for pa, pb in p[3]) for p in lo).most_common(2)))
        top = []
        for e0 in (cs, cs - 1, cs - 2):
            Pe = [p for p in P if p[1] == e0]
            if not Pe:
                continue
            kk = Counter(kof(p) for p in Pe)
            print("   e =", e0, "peaks", len(Pe), "k:", dict(sorted(kk.items())))
            for p in Pe:
                pins = {}
                for j in range(m):
                    pa, pb = p[3][j]
                    pins[F[j]] = ([X[i] for i in range(len(X)) if pa >> i & 1], [X[i] for i in range(len(X)) if pb >> i & 1])
                top.append({"t": p[0], "e": p[1], "k": kof(p), "kinds": p[2], "pins": pins})
        rec["classes"].append({"a": a, "cstar": cs, "covers": st["covers"], "peaks": len(P), "rigid": len(rig),
                               "per_e": dict(per_e), "k": dict(kh), "top": top})
    print("all classes: peaks", tot_peaks, "rigid", tot_rigid, "share %.5f" % (tot_rigid / tot_peaks),
          "k", dict(sorted(allk.items())))
    json.dump(rec, open(os.path.join(HERE, f"s70_peaks_{q}.json"), "w"), default=str)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    for q in [int(v) for v in sys.argv[1:]]:
        run(q)
