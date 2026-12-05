"""Session 33: t1 = top-open columns from TR alone; t2 = candidate families F1..F5."""
import csv
import math
import sys

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17]
HOME = (5, 7, 11, 13, 17, 19, 23)


def Ps(s):
    r = 1
    for p in HOME:
        if p <= s:
            r *= p
    return r


def ctx(s):
    P = Ps(s)
    P6, W, half = 6 * P, 3 * P - 2, (P - 1) // 2
    hp = [p for p in HOME if p <= s]

    def memb(v):
        return v % 6 in (1, 5) and math.gcd(v, P) == 1

    cols = [i for i in range(-half, half + 1) if memb(6 * i + 1) and memb(6 * i - 1)]
    U = set()
    for d in range(1, 3 * P + 1, 2):
        a = P6 - d
        j = (d * d + a) // (2 * a)
        u = 2 * j * a - d * d
        if abs(u) > W:
            continue
        if any(d % p == 0 or (d + 2 * j) % p == 0 for p in [3] + hp):
            continue
        U.add(u)
    with open(f"C:/dev/clean/work/R1/s30_pts_{s}.csv") as fh:
        pts = [tuple(int(v) for v in r) for r in list(csv.reader(fh))[1:]]
    comp = {u for u, a, b, j, y in pts}
    topA = {u for u, a, b, j, y in pts if a > 3 * P - 2}
    sd = set()
    for d in range(1, math.isqrt(W) + 2):
        if d % 2 and d % 3 and math.gcd(d, P) == 1 and d * d <= W:
            sd.add((1 - d * d) // 6)
    return P, W, half, cols, U, comp, topA, sd, memb


if which == "t1":
    for s in SCALES:
        P, W, half, cols, U, comp, topA, sd, memb = ctx(s)
        cs = set(cols)
        topen = [i for i in cols if (6 * i + 1) not in U and (6 * i - 1) not in U]
        topenA = [i for i in cols if (6 * i + 1) not in topA and (6 * i - 1) not in topA]
        twins = [i for i in cols if (6 * i + 1) not in comp and (6 * i - 1) not in comp]
        sd_open = sum(1 for i in sd if i in cs and i in set(topen))
        print(f"s = {s}: home-open columns {len(cols)} (SD {len(sd & cs)}, top-open SD {sd_open}); U_top members "
              f"{len(U)}; top-open {len(topen)} ({len(topen) / len(cols):.4f}); from factor pairs {len(topenA)}, "
              f"differences {len(set(topen) ^ set(topenA))}; twins {len(twins)}, twins not top-open "
              f"{len(set(twins) - set(topen))}", flush=True)

if which == "t2":
    for s in SCALES:
        P, W, half, cols, U, comp, topA, sd, memb = ctx(s)
        cs = set(cols)
        topen = {i for i in cols if (6 * i + 1) not in U and (6 * i - 1) not in U}
        twins = {i for i in cols if (6 * i + 1) not in comp and (6 * i - 1) not in comp}
        overall = len(topen) / len(cols)
        fam = {}
        fam["F1 above SD"] = {i + 1 for i in sd}
        fam["F2 below SD"] = {i - 1 for i in sd}
        fam["F3 centre"] = {i for i in range(-half, half + 1) if abs(6 * i) <= math.isqrt(3 * P)}
        fam["F4 edges"] = {i for i in range(-half, half + 1) if abs(i) >= half - 2}
        sdv = sorted(d for d in range(1, math.isqrt(W) + 2) if d % 2 and d % 3 and math.gcd(d, P) == 1 and d * d <= W)
        j1 = {12 * P + 1 - y * y for y in range(0, math.isqrt(12 * P + 1 + W) + 2, 6)}
        f5 = set()
        for d1, d2 in zip(sdv, sdv[1:]):
            for i in range(-half, half + 1):
                up, lo = 6 * i + 1, 6 * i - 1
                if -d2 * d2 < lo and up < -d1 * d1 and up not in j1 and lo not in j1:
                    f5.add(i)
        fam["F5 SD/j=1 gaps"] = f5
        out = []
        for name, S in fam.items():
            S = S & cs
            struck = [i for i in S if i not in topen]
            op = [i for i in S if i in topen]
            tw = sum(1 for i in op if i in twins)
            out.append((name, len(S), len(struck), len(op), tw, round(len(op) / max(1, len(S)), 3)))
        print(f"s = {s}: overall top-open share {overall:.3f}; (family, home-open columns, top-struck, top-open, "
              f"twins among top-open, share): {out}", flush=True)
