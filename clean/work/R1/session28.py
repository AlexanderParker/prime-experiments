"""Session 28: the band parabolas at the centres (6 P_s)^2."""
import json
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17, 19]
ISP = sieve(10_000_000)
PR = np.nonzero(ISP)[0].astype(np.int64)


def Ps(s):
    r = 1
    for k in PR:
        if k > s:
            break
        if k >= 5:
            r *= int(k)
    return r


def divisors_from(fac):
    ds = [1]
    for p, e in fac.items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return ds


def build(s):
    """For each home-open column (index a = i + half): members' factorisations from the rows s < k <= 6P + 1."""
    PS = Ps(s)
    X0 = 36 * PS * PS
    half = (PS - 1) // 2
    L = 2 * half + 1
    ii = np.arange(-half, half + 1, dtype=np.int64)
    home = np.ones(L, dtype=bool)
    for k in PR:
        if k > s:
            break
        if k < 5:
            continue
        k = int(k)
        home &= ((6 * ii + 1) % k != 0) & ((6 * ii - 1) % k != 0)
    R = 6 * PS + 1
    facs = {e: defaultdict(list) for e in (1, -1)}
    for k in PR:
        if k <= s:
            continue
        if k > R:
            break
        k = int(k)
        inv6 = pow(6, -1, k)
        for e in (1, -1):
            a0 = (((-X0 - e) * inv6) % k + half) % k
            for a in range(a0, L, k):
                if home[a]:
                    facs[e][a].append(k)
    return PS, X0, half, L, ii, home, facs


def member_info(N, primes):
    """Factorisation of N from its primes <= root; returns (fac dict, largest a <= sqrt N, j_min or None)."""
    fac = {}
    m = N
    for p in primes:
        e = 0
        while m % p == 0:
            m //= p
            e += 1
        fac[p] = e
    if m > 1:
        fac[m] = fac.get(m, 0) + 1
    if not primes:
        return fac, None, None
    r = math.isqrt(N)
    best = max(d for d in divisors_from(fac) if d <= r)
    if best == 1:
        return fac, None, None
    return fac, best, None


if which == "t1":
    out = {}
    for s in SCALES:
        PS, X0, half, L, ii, home, facs = build(s)
        sqrt6P = math.isqrt(6 * PS)
        bad = 0
        sd_cols = set()
        a_ = 1
        while (a_ * a_ - 1) // 6 <= half:
            if a_ % 6 in (1, 5) and math.gcd(a_, PS) == 1:
                sd_cols.add((1 - a_ * a_) // 6 + half)
            a_ += 1
        jmin = {}
        smallest_prime = {}
        cnt_pairs = 0
        for a in np.nonzero(home)[0]:
            a = int(a)
            i = a - half
            js = []
            sps = []
            for e in (1, -1):
                N = X0 + 6 * i + e
                primes = facs[e].get(a, [])
                if not primes:
                    continue
                fac, best, _ = member_info(N, primes)
                sps.append(min(primes))
                # identity check on every factor pair of this member (divisors <= sqrt N)
                r = math.isqrt(N)
                for d in divisors_from(fac):
                    if 2 <= d <= r:
                        b = N // d
                        j = (d + b) // 2 - 6 * PS
                        y = (b - d) // 2
                        cnt_pairs += 1
                        bad += (j < 0) or (6 * i + e != j * (12 * PS + j) - y * y)
                if best:
                    js.append((best + N // best) // 2 - 6 * PS)
            jmin[a] = min(js) if js else None
            smallest_prime[a] = min(sps) if sps else None
        sd_bad = sum(1 for a, j in jmin.items() if (j == 0) != (a in sd_cols))
        cols = [a for a in jmin if a not in sd_cols]
        twins = [a for a in cols if jmin[a] is None]
        # record structures: middle rows s < k <= sqrt(6P), then bands
        mid_struck = [a for a in cols if smallest_prime[a] is not None and smallest_prime[a] <= sqrt6P]
        left = [a for a in cols if a not in set(mid_struck)]
        band_removed = [a for a in left if jmin[a] is not None]
        share_left = len(left) / len(cols)
        band_share = len(band_removed) / len(left)
        print(f"s = {s}: P = {PS}, sqrt(6P) = {sqrt6P}; factor pairs checked {cnt_pairs}, identity mismatches {bad}; "
              f"j_min = 0 exactly at SD: mismatches {sd_bad} ({len(sd_cols)} SD)", flush=True)
        print(f"   non-SD home-open {len(cols)}; middle rows leave {len(left)} ({share_left:.3f}); band rows remove "
              f"{len(band_removed)} of them ({band_share:.3f}); left by both: {len(left) - len(band_removed)}, twins {len(twins)}", flush=True)
        # J curve over band edges
        edges = [0] + [3 * PS * (q - 1) ** 2 / q for q in range(2, 13)]
        jmax = max(j for j in jmin.values() if j is not None)
        curve = []
        for J in edges + [jmax]:
            rem = [a for a in cols if jmin[a] is None or jmin[a] > J]
            tws = sum(1 for a in rem if jmin[a] is None)
            curve.append((round(J / PS, 3), len(rem), round(tws / len(rem), 4)))
        print(f"   J/P, columns with j_min > J, twin share among them: {curve}", flush=True)
        # band of the minimal pair: q = floor(6P / a_best)
        qcount = defaultdict(int)
        for a in cols:
            if jmin[a] is None:
                continue
            # recover q from j: a_best solves j = (a + N/a)/2 - 6P; approximate with the band edges
            j = jmin[a]
            q = 1
            while q < 10 ** 6 and j >= 3 * PS * q * q / (q + 1):
                q += 1
            qcount[q] += 1
        print("   struck columns by the band q of their nearest factor pair:", dict(sorted(qcount.items())[:12]), flush=True)
        out[s] = {"jmin": {int(a - half): (None if jmin[a] is None else int(jmin[a])) for a in cols}}
    json.dump({str(s): v for s, v in out.items()}, open("C:/dev/clean/work/R1/s28_jmin.json", "w"))

if which == "t2":
    for s in SCALES:
        PS, X0, half, L, ii, home, facs = build(s)
        P6 = 6 * PS
        bad = 0
        sd_cols = set()
        a_ = 1
        while (a_ * a_ - 1) // 6 <= half:
            if a_ % 6 in (1, 5) and math.gcd(a_, PS) == 1:
                sd_cols.add((1 - a_ * a_) // 6 + half)
            a_ += 1
        band_semi = defaultdict(lambda: [0, 0])
        tw_dist, pm_dist = [], []
        for a in np.nonzero(home)[0]:
            a = int(a)
            if a in sd_cols:
                continue
            i = a - half
            infos = []
            for e in (1, -1):
                N = X0 + 6 * i + e
                primes = facs[e].get(a, [])
                if not primes:
                    infos.append(None)
                    continue
                fac, best, _ = member_info(N, primes)
                r = math.isqrt(N)
                js = [(d + N // d) // 2 - P6 for d in divisors_from(fac) if 2 <= d <= r]
                jb = (best + N // best) // 2 - P6
                bad += jb != min(js)
                infos.append((jb, best, sum(fac.values())))
            comp = [x for x in infos if x is not None]
            if not comp and s > 13:
                continue
            if not comp and s <= 13:
                # twin: nearest parabola point over j < 1.5P for each member
                for e in (1, -1):
                    u = 6 * i + e
                    best_d = None
                    for j in range(0, int(1.5 * PS) + 1):
                        v = j * (12 * PS + j) - u
                        if v < 0:
                            continue
                        y = math.isqrt(v)
                        for yy in (y - 2, y - 1, y, y + 1, y + 2, y + 3):
                            if P6 + j - yy >= 2 and (j * (12 * PS + j) - yy * yy) % 6 in (1, 5):
                                dd = abs(j * (12 * PS + j) - yy * yy - u)
                                if best_d is None or dd < best_d:
                                    best_d = dd
                    tw_dist.append(best_d)
                continue
            jcol = min(x[0] for x in comp)
            astar = max(x[1] for x in comp if x[0] == jcol)
            q = P6 // astar
            semi = all(x[2] == 2 for x in comp)
            band_semi[min(q, 4)][0] += 1
            band_semi[min(q, 4)][1] += semi
            # prime members of struck columns (control for distances), sample every 7th
            if a % 7 == 0 and s <= 13:
                for e, x in zip((1, -1), infos):
                    if x is None:
                        u = 6 * i + e
                        best_d = None
                        for j in range(0, int(1.5 * PS) + 1):
                            v = j * (12 * PS + j) - u
                            if v < 0:
                                continue
                            y = math.isqrt(v)
                            for yy in (y - 2, y - 1, y, y + 1, y + 2, y + 3):
                                if P6 + j - yy >= 2 and (j * (12 * PS + j) - yy * yy) % 6 in (1, 5):
                                    dd = abs(j * (12 * PS + j) - yy * yy - u)
                                    if best_d is None or dd < best_d:
                                        best_d = dd
                        pm_dist.append(best_d)
        print(f"s = {s}: j_min by a* against the minimum over all pairs: mismatches {bad}")
        print("   share of struck columns whose composite members are all semiprimes, by band q (4 = q >= 4):",
              {q: (v[0], round(v[1] / v[0], 3)) for q, v in sorted(band_semi.items())})
        tw_dist.sort()
        pm_dist.sort()
        print(f"   twins' members: nearest parabola point (j < 1.5P): min {tw_dist[0]}, median {tw_dist[len(tw_dist) // 2]}; "
              f"prime members of struck columns: min {pm_dist[0] if pm_dist else None}, median {pm_dist[len(pm_dist) // 2] if pm_dist else None} "
              f"({len(tw_dist)} and {len(pm_dist)} members)", flush=True)
