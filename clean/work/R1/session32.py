"""Session 32: t1 = transpose law per strike and per band, corollary; t2 = band position, transposed pair, T."""
import csv
import math
import sys
from collections import defaultdict

import numpy as np

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17]
HOME = (5, 7, 11, 13, 17, 19, 23)


def Ps(s):
    r = 1
    for p in HOME:
        if p <= s:
            r *= p
    return r


def load(s):
    with open(f"C:/dev/clean/work/R1/s30_pts_{s}.csv") as fh:
        rows = list(csv.reader(fh))[1:]
    return [tuple(int(v) for v in r) for r in rows]


def isq(v):
    if v < 0:
        return None
    r = math.isqrt(v)
    return r if r * r == v else None


def setup(s):
    P = Ps(s)
    pts = load(s)
    on = defaultdict(list)
    for u, a, b, j, y in pts:
        if a > 3 * P - 2:
            on[u].append((j, y, a))
    ups = [(u, j, y, a) for u in on if u % 6 == 1 for (j, y, a) in on[u]]
    trip = set()
    for u in on:
        if u % 6 == 1 and (u - 2) in on:
            for j, y, a in on[u]:
                for jp, yp, ap in on[u - 2]:
                    trip.add((u, j, jp))
    return P, on, ups, trip


def ks_for(j, P):
    jmax = (3 * P) // 2 + 2
    klo = j - jmax
    r = j % 3 if (j % 3) % 2 == 1 else j % 3 + 3
    start = klo + ((r - klo) % 6)
    return np.arange(start, j + 1, 6, dtype=np.int64)


def sq_np(D):
    ok = D >= 0
    r = np.zeros_like(D)
    r[ok] = np.floor(np.sqrt(D[ok].astype(np.float64))).astype(np.int64)
    for c in (-1, 1):
        cand = r + c
        hit = ok & (cand >= 0) & (cand * cand == D)
        r[hit] = cand[hit]
    return ok & (r * r == D), r


if which == "t1":
    for s in SCALES:
        P, on, ups, trip = setup(s)
        P6, W = 6 * P, 3 * P - 2
        # per strike, exact form
        exact = set()
        for u, j, y, a in ups:
            ks = ks_for(j, P)
            M = ks * (12 * P + 2 * j - ks) - 2
            hit, yp = sq_np(y * y - M)
            for kk, ypp in zip(ks[hit].tolist(), yp[hit].tolist()):
                t = y - ypp
                if ypp >= 0 and a + t - kk > 3 * P - 2 and j - kk >= 0:
                    exact.add((u, j, j - kk))
        # per parabola j, band form
        upset = {(j, y): u for u, j, y, a in ups}
        band_trip = set()
        nonstrike = 0
        empty_j = {}
        for j in sorted({j for u, j, y, a in ups}):
            Q = j * (12 * P + j)
            x = P6 + j
            ylo = math.isqrt(max(0, Q - W))
            Xs = [X for X in range(max(0, ylo - 1), math.isqrt(Q + W) + 2)
                  if X % 2 == (j + 1) % 2 and abs(Q - X * X) <= W and x - X > 3 * P - 2]
            ks = ks_for(j, P)
            M = ks * (12 * P + 2 * j - ks) - 2
            any_div = False
            for X in Xs:
                hit, yp = sq_np(X * X - M)
                for kk, ypp in zip(ks[hit].tolist(), yp[hit].tolist()):
                    t = X - ypp
                    a = x - X
                    if ypp >= 0 and a + t - kk > 3 * P - 2 and j - kk >= 0:
                        any_div = True
                        if (j, X) in upset and (upset[(j, X)] - 2) in on:
                            band_trip.add((upset[(j, X)], j, j - kk))
                        else:
                            nonstrike += 1
            empty_j[j] = not any_div
        bad_cor = sum(1 for (u, j, jp) in trip if empty_j[j])
        n_empty = sum(1 for u, j, y, a in ups if empty_j[j])
        print(f"s = {s}: upper top strikes {len(ups)}; exact per strike {len(exact)} triples, differences with L1 "
              f"{len(exact ^ trip)}; band form {len(band_trip)} triples, differences {len(band_trip ^ trip)}; band "
              f"divisors that are not strikes {nonstrike}; strikes whose parabola has every band empty {n_empty} "
              f"({n_empty / max(1, len(ups)):.3%}); corollary exceptions {bad_cor}", flush=True)

if which == "t2":
    for s in SCALES:
        P, on, ups, trip = setup(s)
        P6, W = 6 * P, 3 * P - 2
        yof = {}
        for u in on:
            for j, y, a in on[u]:
                yof[(u, j)] = (y, a)
        bad = 0
        kmax_ratio = 0.0
        top_in_M = 0
        devs = []
        out_band = 0
        rows = []
        for (u, j, jp) in sorted(trip):
            y, a = yof[(u, j)]
            yp, ap = yof[(u - 2, jp)]
            x, xp = P6 + j, P6 + jp
            k, t = j - jp, y - yp
            M = k * (12 * P + 2 * j - k) - 2
            ss = y + yp
            bad += (M + 2 != x * x - xp * xp) + (M + 2 != k * (2 * x - k)) + (M != y * y - yp * yp) + (M != t * ss)
            # T and T(T)
            T1 = (x, xp, y, yp)
            T2 = (T1[0], T1[2], T1[1], T1[3])
            bad += T2 != (x, y, xp, yp)
            bad += (x - y != a) + (xp - yp != ap)
            kr = abs(k) / math.sqrt(abs(M + 2))
            kmax_ratio = max(kmax_ratio, kr)
            rt = abs(t) / math.sqrt(abs(M))
            top_in_M += rt > 0.5
            # band of (j, k): t over X in W_j
            Q = j * (12 * P + j)
            Xs = [X for X in range(max(0, math.isqrt(max(0, Q - W)) - 1), math.isqrt(Q + W) + 2)
                  if X % 2 == (j + 1) % 2 and abs(Q - X * X) <= W and x - X > 3 * P - 2 and X * X - M >= 0]
            tb = [X - math.sqrt(X * X - M) for X in Xs]
            lo, hi = min(tb), max(tb)
            out_band += not (lo - 1e-9 <= t <= hi + 1e-9)
            if min(j, jp) >= P / 100:
                if k > 0:
                    r = math.sqrt(jp * (12 * P + jp) / (j * (12 * P + j)))
                else:
                    r = math.sqrt(j * (12 * P + j) / (jp * (12 * P + jp)))
                devs.append(abs(math.sqrt((1 - r) / (1 + r)) - rt))
            rows.append((k, t, round(rt, 3), round(kr, 3), round(lo / math.sqrt(abs(M)), 3), round(hi / math.sqrt(abs(M)), 3)))
        n = len(trip)
        print(f"s = {s}: both-top triples {n}; identity / T exceptions {bad}; max |k|/sqrt|M+2| {kmax_ratio:.4f} "
              f"(bound {math.sqrt((1.5 * P + 2) / (12 * P)):.4f}); share |t| > sqrt|M|/2: "
              f"{top_in_M}/{n} = {top_in_M / max(1, n):.3f}; t outside its band {out_band}; rho deviation "
              f"(min(j,j') >= P/100, {len(devs)} triples): max {max(devs) if devs else 0:.4f}", flush=True)
        rows.sort(key=lambda r: r[2])
        print("   (k, t, |t|/sqrt|M|, |k|/sqrt|M+2|, band lo, band hi in units of sqrt|M|), lowest and highest:",
              rows[:3], rows[-3:], flush=True)
