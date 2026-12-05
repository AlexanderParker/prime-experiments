"""Session 38: failing vectors by roots (minimal covers, shared classes) and their lifts R, R_6 (CRT and direct scan)."""
import math
import sys
from itertools import combinations, product

import numpy as np

which = sys.argv[1]
NEXT = {5: 7, 7: 11, 11: 13, 13: 17, 17: 19, 19: 23, 23: 29, 29: 31, 31: 37, 37: 41}


def isprime(n):
    if n < 2:
        return False
    for f in range(2, math.isqrt(n) + 1):
        if n % f == 0:
            return False
    return True


def gears(g):
    return [h for h in range(5, g + 1) if isprime(h)]


def mask(h, phi, hi):
    m = 0
    for i in range(1, hi + 1):
        if (phi + 6 * i) % h in (0, 2):
            m |= 1 << (i - 1)
    return m


def failing_vectors(g, family):
    gp = NEXT[g]
    L = (gp * gp - g * g) // 6
    hi = L - 1
    full = (1 << hi) - 1
    hs = gears(g)
    choices = []
    for h in hs:
        if family == "S" and h == g:
            choices.append([0])
        else:
            choices.append(sorted({(r * r) % h for r in range(1, h)}))
    masks = [np.array([mask(h, p, hi) for p in ch], dtype=np.int64) for h, ch in zip(hs, choices)]
    acc = masks[0].copy()
    idx = [np.arange(len(choices[0]))]
    for k in range(1, len(hs)):
        acc = (acc[:, None] | masks[k][None, :]).reshape(-1)
    fullidx = np.nonzero(acc == full)[0]
    sizes = [len(c) for c in choices]
    vecs = []
    for f in fullidx.tolist():
        v = []
        for k in range(len(hs) - 1, -1, -1):
            v.append(choices[k][f % sizes[k]])
            f //= sizes[k]
        vecs.append(tuple(reversed(v)))
    return hs, hi, vecs


def roots(h, phi):
    return sorted({r for r in range(h) if (r * r) % h == phi})


def crt(res, mods):
    M = 1
    for m in mods:
        M *= m
    x = 0
    for r, m in zip(res, mods):
        Mi = M // m
        x += r * Mi * pow(Mi, -1, m)
    return x % M, M


if which == "t1":
    for g, fam in ((17, "card"), (29, "card"), (29, "S")):
        hs, hi, vecs = failing_vectors(g, fam)
        full = (1 << hi) - 1
        in_every = set(hs)
        cover_sizes = {}
        for v in vecs:
            ms = {h: mask(h, p, hi) for h, p in zip(hs, v)}
            mins = []
            for k in range(1, len(hs) + 1):
                for sub in combinations(hs, k):
                    u = 0
                    for h in sub:
                        u |= ms[h]
                    if u == full and not any(set(m) <= set(sub) for m in mins):
                        mins.append(sub)
            for m in mins:
                cover_sizes[len(m)] = cover_sizes.get(len(m), 0) + 1
            in_every &= set.intersection(*[set(m) for m in mins])
        shared = [(h, vecs[0][k]) for k, h in enumerate(hs) if all(v[k] == vecs[0][k] for v in vecs)]
        real = {h: (g * g) % h for h in hs}
        print(f"g = {g}, {fam}: failing {len(vecs)}; minimal covers by size {dict(sorted(cover_sizes.items()))}; gears in "
              f"every minimal cover {sorted(in_every)}; shared classes (h, phi) {shared}; real phases at those gears "
              f"{[(h, real[h]) for h, _ in shared]}", flush=True)
        # per gear: how many distinct phases appear among failing vectors
        spread = {h: len({v[k] for v in vecs}) for k, h in enumerate(hs)}
        print(f"   distinct phases per gear among failing vectors {spread}; real vector phases {real}", flush=True)

if which == "t2":
    for g, fam in ((17, "card"), (29, "card"), (29, "S")):
        hs, hi, vecs = failing_vectors(g, fam)
        P = 1
        for h in hs:
            P *= h
        best = None
        best6 = None
        allR6 = []
        for v in vecs:
            rset = [roots(h, p) for h, p in zip(hs, v)]
            mv = None
            mv6 = None
            for ch in product(*rset):
                R, M = crt(list(ch), hs)
                Rp = R if R > 0 else M
                mv = Rp if mv is None or Rp < mv else mv
                for c6 in (1, 5):
                    R6, M6 = crt(list(ch) + [c6], hs + [6])
                    R6 = R6 if R6 > 0 else M6
                    mv6 = R6 if mv6 is None or R6 < mv6 else mv6
            allR6.append(mv6)
            if best is None or mv < best[0]:
                best = (mv, v)
            if best6 is None or mv6 < best6[0]:
                best6 = (mv6, v)
        allR6.sort()
        gp = NEXT[g]
        print(f"g = {g}, {fam}: failing {len(vecs)}; least R {best[0]}; least R_6 {best6[0]} (g'^2 = {gp * gp}, "
              f"sqrt(6P) = {math.isqrt(6 * P)}, 6P = {6 * P}); R_6 smallest five {allR6[:5]}; median {allR6[len(allR6) // 2]}",
              flush=True)
        # direct scan for the least failing R_6
        masks = {(h, p): mask(h, p, hi) for h in hs for p in range(h)}
        full = (1 << hi) - 1
        R = 1
        found = None
        while R <= 6 * P:
            if R % 2 and R % 3 and (fam == "S" and R % g == 0 and all(R % h for h in hs if h != g)
                                    or fam == "card" and all(R % h for h in hs)):
                u = 0
                for h in hs:
                    u |= masks[(h, (R * R) % h)]
                if u == full:
                    found = R
                    break
            R += 1
        fac = []
        x = found
        for p in range(2, int(math.isqrt(found)) + 2):
            while x % p == 0:
                fac.append(p)
                x //= p
        if x > 1:
            fac.append(x)
        print(f"   scan: least failing R_6 = {found} = {' x '.join(map(str, fac))}; equals CRT minimum: {found == best6[0]}; "
              f"its square {found * found}, columns {found * found + 4}..{found * found + 6 * hi} all struck by 5..{g}",
              flush=True)

if which == "t3":
    g = int(sys.argv[2])
    fam = sys.argv[3]
    hs = gears(g)
    gp = NEXT[g]
    L = (gp * gp - g * g) // 6
    hi = L - 1
    full = (1 << hi) - 1
    masks = {(h, p): mask(h, p, hi) for h in hs for p in range(h)}
    R = 1
    found = None
    while True:
        if R % 2 and R % 3 and (fam == "S" and R % g == 0 and all(R % h for h in hs if h != g)
                                or fam == "card" and all(R % h for h in hs)):
            u = 0
            for h in hs:
                u |= masks[(h, (R * R) % h)]
            if u == full:
                found = R
                break
        R += 1
        if R > 2 * 10 ** 7:
            break
    print(f"g = {g}, {fam}: L - 1 = {hi}; least failing R_6 = {found} (g'^2 = {gp * gp})", flush=True)
