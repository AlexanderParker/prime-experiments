"""Session 23. T1: rows above s on the home period around (6 P_s)^2. T2: the phase across scales."""
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(10_000_000)
PR = np.nonzero(ISP)[0].astype(np.int64)
SCALES = [7, 11, 13, 17, 19]
NEXT = {7: 11, 11: 13, 13: 17, 17: 19, 19: 23}


def Ps(s):
    r = 1
    for k in PR:
        if k > s:
            break
        if k >= 5:
            r *= int(k)
    return r


def period(s, rows_hi=None):
    """Home-open mask, striker count and first striker over the period of scale s."""
    PS = Ps(s)
    X = 36 * PS * PS
    half = (PS - 1) // 2
    L = 2 * half + 1
    home = np.ones(L, dtype=bool)
    for k in PR:
        if k > s:
            break
        if k < 5:
            continue
        k = int(k)
        inv6 = pow(6, -1, k)
        for e in (1, -1):
            home[(((-e) * inv6) % k + half) % k::k] = False
    R = math.isqrt(X + 3 * PS) if rows_hi is None else rows_hi
    cnt = np.zeros(L, dtype=np.int32)
    first = np.zeros(L, dtype=np.int64)
    for k in PR:
        if k <= s:
            continue
        if k > R:
            break
        k = int(k)
        inv6 = pow(6, -1, k)
        for e in (1, -1):
            a0 = (((-X - e) * inv6) % k + half) % k
            cnt[a0::k] += 1
            v = first[a0::k]
            v[v == 0] = k
    return PS, X, half, home, cnt, first, R


if which == "t1":
    tot_pred = Counter()
    tot_meas = Counter()
    tot_var = Counter()
    nb_meas = Counter()
    nb_pred = Counter()
    nb_var = Counter()
    for s in SCALES:
        PS, X, half, home, cnt, first, R = period(s)
        H = int(home.sum())
        zero = int((home & (cnt == 0)).sum())
        mean = float(cnt[home].mean())
        rows_above = [int(k) for k in PR if s < k <= R]
        pred_mean = 2 * sum(1 / k for k in rows_above)
        f = Counter(int(v) for v in first[home])
        small = rows_above[:5]
        surv = 1.0
        share = {}
        for k in rows_above[:5]:
            share[k] = 2 / k * surv
            surv *= 1 - 2 / k
        print(f"s = {s}: home-open {H}, zero strikers {zero}, mean strikers {mean:.3f} (2 sum 1/k = {pred_mean:.3f}), "
              f"rows above s to {R}: {len(rows_above)}")
        print("   strikers per column:", dict(sorted(Counter(int(v) for v in cnt[home]).items())[:10]))
        print("   first striker, measured vs predicted:", [(k, f[k], round(H * share[k], 1)) for k in small])
        for idx, k in enumerate(small):
            tot_meas[idx] += f[k]
            tot_pred[idx] += H * share[k]
            tot_var[idx] += H * share[k] * (1 - share[k])
        # neighbours of twins
        ho = np.nonzero(home)[0]
        pos = {int(a): n for n, a in enumerate(ho)}
        tw = [int(a) for a in ho if cnt[a] == 0]
        nbs = []
        for a in tw:
            n = pos[a]
            for m in (n - 1, n + 1):
                if 0 <= m < len(ho) and cnt[ho[m]] > 0:
                    nbs.append(int(ho[m]))
        fn = Counter(int(first[a]) for a in nbs)
        # predicted for neighbours: share among struck columns
        struck_share = {k: share[k] / (1 - (zero / H)) for k in small}
        for idx, k in enumerate(small):
            nb_meas[idx] += fn[k]
            nb_pred[idx] += len(nbs) * struck_share[k]
            nb_var[idx] += len(nbs) * struck_share[k] * (1 - struck_share[k])
        print(f"   twins {len(tw)}, struck neighbours {len(nbs)}; their first strikers:", [(k, fn[k]) for k in small],
              "; examples (twin i: left neighbour i first striker, right):",
              [(a - half, [(int(ho[m]) - half, int(first[ho[m]])) for m in (pos[a] - 1, pos[a] + 1) if 0 <= m < len(ho)]) for a in tw[:3]])
    print("summed over scales, first striker by rank above s (measured, predicted, z):",
          [(i + 1, tot_meas[i], round(tot_pred[i], 1), round((tot_meas[i] - tot_pred[i]) / math.sqrt(tot_var[i]), 2)) for i in range(5)])
    print("neighbours of twins, first striker by rank (measured, predicted among struck, z):",
          [(i + 1, nb_meas[i], round(nb_pred[i], 1), round((nb_meas[i] - nb_pred[i]) / math.sqrt(nb_var[i]), 2)) for i in range(5)])

if which == "t2":
    for s in SCALES[:-1]:
        s2 = NEXT[s]
        PS, X, half, home, cnt, first, R = period(s)
        PS2, X2, half2, home2, cnt2, first2, R2 = period(s2, rows_hi=None)
        # common range |i| <= half; index in scale s2 arrays: i + half2
        I = np.arange(-half, half + 1)
        h1 = home
        h2 = home2[I + half2]
        both = h1 & h2
        # same-row persistence: row k strikes i at s and at s2
        kept = np.zeros(len(I), dtype=bool)
        special = 0
        rows = [int(k) for k in PR if s2 < k <= min(R, R2)]
        for k in rows:
            inv6 = pow(6, -1, k)
            c1 = {((-X - e) * inv6) % k for e in (1, -1)}
            c2 = {((-X2 - e) * inv6) % k for e in (1, -1)}
            com = c1 & c2
            if com:
                special += 1
                for c in com:
                    kept[(c + half) % k::k] = True
            # the law: c2 = s2^2 c1 in the member coordinate
        st1 = both & (cnt[:] > 0)
        st2 = both & (cnt2[I + half2] > 0)
        tw2 = both & (cnt2[I + half2] == 0)
        print(f"s = {s} -> s' = {s2}: common home-open columns {int(both.sum())}; struck at s {int(st1.sum())}, at s' {int(st2.sum())}; "
              f"struck at both by one same row {int((both & kept & st1 & st2).sum())}; rows (k > s') sharing a struck class: {special} of {len(rows)}")
        tw2_struck1 = int((tw2 & (cnt > 0)).sum())
        print(f"   twins of s' in the common range: {int(tw2.sum())}; of them struck at s: {tw2_struck1} "
              f"(share {tw2_struck1 / max(1, int(tw2.sum())):.3f}; share of all common home-open columns struck at s: {int(st1.sum()) / int(both.sum()):.3f})")
    # the phase law check
    bad = 0
    for s in SCALES[:-1]:
        s2 = NEXT[s]
        PS = Ps(s)
        for k in [int(k) for k in PR if 23 < k < 5000]:
            c1 = 36 * PS * PS % k
            c2 = 36 * (PS * s2) ** 2 % k
            bad += c2 != (s2 * s2 * c1) % k
    print("phase law c_k(s') = s'^2 c_k(s) mod k: mismatches", bad)
