"""Session 68, line S: every tuple of every class on 5..19, 5..23, 5..29; its run end e and its rigid point r0.

Two teeth: the free row p at the phase u strikes n iff n = u or u + h_p (mod p); class A = u, class B = u + h_p.
Row 5 at its class a: the column n is fixed iff (n + a) mod 5 is not 1 or 4.  Run end e: the first fixed column
no free row strikes.  Rigid point r0: the first fixed column r < e at which every free row has a pin (a column of
E_r = the fixed columns <= r struck by that row alone) in each class.  Pins persist, so the flags accumulate.
Output: s68_rigid_{q}.npz (the phases, e, r0 of every tuple with a rigid point) and a printed summary.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def run(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    full = (1 << (2 * m)) - 1
    total = 0
    nrig = 0
    hist = Counter()
    ehist = Counter()
    keep = []
    gate = []
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        emax = 0
        for u0 in range(F[0]):
            shape = tuple(F[1:])
            N = int(np.prod(shape))
            U = np.empty((N, m), dtype=np.int16)
            U[:, 0] = u0
            idx = np.unravel_index(np.arange(N, dtype=np.int64), shape)
            for j in range(1, m):
                U[:, j] = idx[j - 1]
            del idx
            flags = np.zeros(N, dtype=np.int32)
            rp = np.full(N, -1, dtype=np.int16)
            x = 1
            while len(U):
                if fixed(a, x):
                    cnt = np.zeros(len(U), dtype=np.int8)
                    bit = np.zeros(len(U), dtype=np.int32)
                    for j in range(m):
                        r = (x - U[:, j]) % F[j]
                        sA = r == 0
                        sB = r == H[j]
                        s = sA | sB
                        cnt += s
                        bit[sA] = 1 << (2 * j)
                        bit[sB] = 1 << (2 * j + 1)
                    dead = cnt == 0
                    if dead.any():
                        nd = int(dead.sum())
                        total += nd
                        ehist[x] += nd
                        emax = max(emax, x)
                        dr = dead & (rp >= 0)
                        if dr.any():
                            g = x - rp[dr]
                            for k, v in Counter(g.tolist()).items():
                                hist[k] += v
                            nrig += int(dr.sum())
                            keep.append(np.concatenate([U[dr], np.full((int(dr.sum()), 1), x, np.int16),
                                                        rp[dr][:, None], np.full((int(dr.sum()), 1), a, np.int16)],
                                                       axis=1))
                        live = ~dead
                        U, flags, rp, cnt, bit = U[live], flags[live], rp[live], cnt[live], bit[live]
                    one = cnt == 1
                    flags[one] |= bit[one]
                    nr = (flags == full) & (rp < 0)
                    rp[nr] = x
                x += 1
        gate.append((a, cs, emax))
    K = np.concatenate(keep) if keep else np.zeros((0, m + 3), np.int16)
    np.savez_compressed(os.path.join(HERE, f"s68_rigid_{q}.npz"), K=K, free=np.array(F), h=np.array(H))
    return dict(q=q, F=F, total=total, nrig=nrig, hist=hist, gate=gate, K=K, ehist=ehist)


if __name__ == "__main__":
    for q in [int(v) for v in sys.argv[1:]]:
        R = run(q)
        print("=== 5..%d" % q, "free", R["F"])
        print("gate (a, c*, max run end):", R["gate"], "all equal:", all(c == e for _, c, e in R["gate"]))
        print("tuples", R["total"], "with a rigid point", R["nrig"], "share %.6f" % (R["nrig"] / R["total"]))
        h = R["hist"]
        print("e - r0:", dict(sorted(h.items())))
        mx = max(h) if h else None
        print("max e - r0", mx, "in units of q %.3f" % (mx / q) if mx else "", "exceptions (e - r0 >= q):",
              sum(v for k, v in h.items() if k >= q))
        if h:
            print("mode", max(h, key=h.get))
