"""Session 31: t1 = the both-top columns built from (k, t) alone (compiled loop); t2 = the lower member next to an
upper top strike (ladder L1, class L2, near side L3, residue sieve)."""
import csv
import math
import sys
from collections import defaultdict

import numpy as np
from numba import njit

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17]
HOME = (5, 7, 11, 13, 17, 19, 23)


def Ps(s):
    r = 1
    for p in HOME:
        if p <= s:
            r *= p
    return r


def home(s):
    return [p for p in HOME if p <= s]


def load(s):
    with open(f"C:/dev/clean/work/R1/s30_pts_{s}.csv") as fh:
        rows = list(csv.reader(fh))[1:]
    return [tuple(int(v) for v in r) for r in rows]  # (u, a, b, j, y)


def top_pairs_from_A(s):
    P = Ps(s)
    pts = load(s)
    on = defaultdict(list)
    for u, a, b, j, y in pts:
        if a > 3 * P - 2:
            on[u].append((j, y, a))
    trip = set()
    for u in on:
        if u % 6 == 1 and (u - 2) in on:
            for j, y, a in on[u]:
                for jp, yp, ap in on[u - 2]:
                    trip.add((u, j, jp))
    return on, trip


@njit(cache=True)
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(cache=True)
def build_kt(P, W, out, outf):
    P6 = 6 * P
    X0 = 36 * P * P
    kmax = (3 * P) // 2 + 2
    n = 0
    zlim = (15 * P) // 2 + 2
    for ka in range(1, kmax + 1, 2):
        if ka % 3 == 0:
            continue
        for sg in (1, -1):
            k = sg * ka
            tmax = int(math.sqrt(2.0 * ka * zlim + ka * ka + 2.0)) + 2
            for ta in range(ka + 2, tmax + 1, 2):
                t = sg * ta
                m = k * k - t * t - 2
                D = float(t * t - k * k)
                zs = (k * float(m) + ta * math.sqrt(float(m) * float(m) + 144.0 * D * float(P) * float(P))) / (2.0 * D)
                if zs > zlim + 2:
                    continue
                z0 = int(math.floor(zs))
                for z in (z0, z0 + 1):
                    if z < P6:
                        continue
                    num = 2 * k * z + m
                    if num % (2 * ta) != 0:
                        continue
                    yp = num // (2 * t)
                    if yp < 0:
                        continue
                    y = yp + t
                    if y < 0:
                        continue
                    jp = z - P6
                    j = jp + k
                    if j < 0:
                        continue
                    ulo = z * z - X0 - yp * yp
                    if ulo < -W or ulo + 2 > W:
                        continue
                    if (ulo + 2) % 6 != 1:
                        continue
                    ap = z - yp
                    a = z + k - y
                    if ap <= 3 * P - 2 or a <= 3 * P - 2:
                        continue
                    if gcd(abs(ulo), P) != 1 or gcd(abs(ulo + 2), P) != 1:
                        continue
                    out[n, 0] = ulo + 2
                    out[n, 1] = j
                    out[n, 2] = jp
                    out[n, 3] = k
                    out[n, 4] = t
                    outf[n, 0] = zs
                    outf[n, 1] = z
                    n += 1
    return n


if which == "t1":
    for s in SCALES:
        P = Ps(s)
        W = 3 * P - 2
        out = np.zeros((20000, 5), dtype=np.int64)
        outf = np.zeros((20000, 2), dtype=np.float64)
        n = build_kt(P, W, out, outf)
        built = {(int(out[i, 0]), int(out[i, 1]), int(out[i, 2])) for i in range(n)}
        on, trip = top_pairs_from_A(s)
        kt = defaultdict(int)
        worst = 0.0
        tk = 1e9
        for i in range(n):
            k, t = int(out[i, 3]), int(out[i, 4])
            kt[(k, t)] += 1
            zs, z = outf[i]
            worst = max(worst, abs(z - zs) * 4 * math.sqrt(t * t - k * k) / abs(t))
            tk = min(tk, abs(t) / abs(k))
        cols = {u for u, j, jp in built}
        print(f"s = {s}: built {n} triples on {len(cols)} columns; factor pairs {len(trip)} triples on "
              f"{len({u for u, j, jp in trip})} columns; differences built-A {len(built - trip)}, A-built "
              f"{len(trip - built)}; (k, t) with two points {sum(1 for v in kt.values() if v > 1)}; "
              f"max |z0 - z*| 4 sqrt(t^2-k^2)/|t| = {worst:.3f}; min |t|/|k| = {tk:.3f}", flush=True)
        ex = sorted((int(out[i, 3]), int(out[i, 4]), int(out[i, 2]), round(outf[i, 0] - 6 * P, 1), round(6 * P * (abs(int(out[i, 4])) /
                     math.sqrt(int(out[i, 4]) ** 2 - int(out[i, 3]) ** 2) - 1), 1)) for i in range(n))[:6]
        print(f"   (k, t, j', 6P(|t|/sqrt(t^2-k^2) - 1)): {ex}", flush=True)

if which == "t2":
    for s in SCALES:
        P = Ps(s)
        P6, W = 6 * P, 3 * P - 2
        hp = home(s)
        on, trip = top_pairs_from_A(s)
        mods = [16, 9] + [p * p for p in hp]
        sqs = {m: np.zeros(m, dtype=bool) for m in mods}
        for m in mods:
            sqs[m][np.array([(x * x) % m for x in range(m)])] = True
        ups = [(u, j, y, a) for u in on if u % 6 == 1 for (j, y, a) in on[u]]
        found = set()
        bad_l2 = 0
        bad_l3 = 0
        nK0 = 0
        min_surv = None
        surv_list = []
        jmax_lo = (3 * P) // 2 + 2
        for u, j, y, a in ups:
            # admissible k: odd, k = j mod 3, 0 <= j - k <= 1.5P + 2
            klo = j - jmax_lo
            ks = np.arange(klo - ((klo - j) % 6), j + 1, 6, dtype=np.int64)  # k = j mod 6? fix parity below
            # k must be odd and = j mod 3: class mod 6 is the odd residue r with r = j mod 3
            r = j % 3 if (j % 3) % 2 == 1 else j % 3 + 3
            start = klo + ((r - klo) % 6)
            ks = np.arange(start, j + 1, 6, dtype=np.int64)
            ks = ks[(j - ks) >= 0]
            M = ks * (12 * P + 2 * j - ks) - 2
            Dv = y * y - M
            ok = Dv >= 0
            rt = np.zeros_like(Dv)
            rt[ok] = np.floor(np.sqrt(Dv[ok].astype(np.float64))).astype(np.int64)
            for c in (-1, 0, 1):
                pass
            r0 = rt.copy()
            for c in (-1, 1):
                cand = r0 + c
                hit = ok & (cand >= 0) & (cand * cand == Dv)
                rt[hit] = cand[hit]
            sq = ok & (rt * rt == Dv)
            for kk, yp in zip(ks[sq].tolist(), rt[sq].tolist()):
                jp = j - kk
                ap = P6 + jp - yp
                if ap > 3 * P - 2 and jp >= 0 and yp >= 0:
                    found.add((u, j, jp))
                    if j % 2 == 1 and kk % 4 != (j * (y - 1)) % 4:
                        bad_l2 += 1
                    if kk > 0 and ap > a:
                        pass
            # L3: near side empty
            if j % 2 == 1:
                Kp = [k for k in range(1, j + 1, 2) if k % 3 == j % 3 and k % 4 == (j * (y - 1)) % 4]
            else:
                Kp = [k for k in range(1, j + 1, 2) if k % 3 == j % 3]
            if not Kp:
                nK0 += 1
                for jp, yp, ap in on.get(u - 2, []):
                    if ap > a:
                        bad_l3 += 1
            # residue sieve on the admissible k
            keep = np.ones(len(ks), dtype=bool)
            if j % 2 == 1:
                keep &= (ks % 4) == (j * (y - 1)) % 4
            for m in mods:
                keep &= sqs[m][(y * y - M) % m]
            nsurv = int(keep.sum())
            surv_list.append(nsurv)
        surv_list.sort()
        print(f"s = {s}: upper top strikes {len(ups)}; L1 triples {len(found)} on {len({u for u, j, jp in found})} "
              f"columns; factor pairs {len(trip)}; differences L1-A {len(found - trip)}, A-L1 {len(trip - found)}; "
              f"L2 exceptions {bad_l2}; strikes with K+ empty {nK0}, L3 exceptions {bad_l3}", flush=True)
        if surv_list:
            print(f"   residue sieve survivors per strike: min {surv_list[0]}, 10th percentile "
                  f"{surv_list[len(surv_list) // 10]}, median {surv_list[len(surv_list) // 2]}, strikes with 0: "
                  f"{sum(1 for v in surv_list if v == 0)}; moduli {mods}", flush=True)
