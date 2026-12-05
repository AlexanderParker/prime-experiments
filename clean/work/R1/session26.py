"""Session 26, T1: stripe counts nu_k(i), weights w(i), and the twins of the period."""
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
src23 = open("C:/dev/clean/work/R1/session23.py", encoding="utf-8").read()
sys.argv = ["x", "none"]
exec(src23[: src23.index('if which == "t1":')])

pooled_top = pooled_bot = 0
pooled_top_e = pooled_bot_e = 0.0
bad_formula = 0
lines = []
for s in (13, 17, 19):
    PS, X, half, home, cnt, first, R = period(s)
    L = len(home)
    ii = np.arange(-half, half + 1, dtype=np.int64)
    sd = np.zeros(L, dtype=bool)
    a = 1
    while (a * a - 1) // 6 <= half:
        if a % 6 in (1, 5) and math.gcd(a, PS) == 1:
            sd[(1 - a * a) // 6 + half] = True
        a += 1
    cols = home & ~sd
    rows = [int(k) for k in PR if s < k <= 97]
    logw = np.zeros(L)
    nus = {}
    for k in rows:
        qr = np.full(k, -1, dtype=np.int64)
        for c in range(1, k):
            qr[c * c % k] = 1
        qr[0] = 0
        Lp = qr[(-(6 * ii + 1)) % k]
        Lm = qr[(-(6 * ii - 1)) % k]
        nu = 2 + Lp + Lm
        nus[k] = nu
        logw += np.log(1 - nu / k)
        if s == 13:
            inv = pow(36 * PS * PS, -1, k)
            for idx in np.nonzero(cols)[0]:
                i = int(ii[idx])
                direct = sum(1 for t in range(k) if (36 * PS * PS * t * t + 6 * i + 1) % k == 0 or
                             (36 * PS * PS * t * t + 6 * i - 1) % k == 0)
                bad_formula += direct != int(nu[idx])
    w = np.exp(logw)
    idx = np.nonzero(cols)[0]
    wc = w[idx]
    tw = (cnt[idx] == 0)
    ntw = int(tw.sum())
    scale = ntw / wc.sum()
    order = np.argsort(wc, kind="stable")
    dec = np.array_split(order, 10)
    obs_l, exp_l, z_l = [], [], []
    for d in dec:
        o = int(tw[d].sum())
        e = float(wc[d].sum() * scale)
        p = e / len(d)
        sdv = math.sqrt(len(d) * p * (1 - p))
        obs_l.append(o)
        exp_l.append(round(e, 1))
        z_l.append(round((o - e) / sdv, 2))
    pooled_bot += obs_l[0]
    pooled_top += obs_l[-1]
    pooled_bot_e += exp_l[0]
    pooled_top_e += exp_l[-1]
    k1 = rows[0]
    four = idx[nus[k1][idx] == 4]
    o4 = int((cnt[four] == 0).sum())
    e4 = float(w[four].sum() * scale)
    print(f"s = {s}: columns {len(idx)}, twins {ntw}; weight range {wc.min():.4f} .. {wc.max():.4f} (mean {wc.mean():.4f})")
    print(f"   twins by weight decile (low to high): observed {obs_l}; model {exp_l}; z {z_l}")
    print(f"   columns with nu = 4 under row {k1}: {len(four)}, twins {o4}, model {e4:.1f}")
    twi = idx[tw]
    low = twi[np.argsort(w[twi])[:3]]
    for t_ in low:
        i = int(ii[t_])
        st = []
        for k in rows:
            inv = pow(36 * PS * PS, -1, k)
            cl = sorted(t for t in range(k) if (36 * PS * PS * t * t + 6 * i + 1) % k == 0 or
                        (36 * PS * PS * t * t + 6 * i - 1) % k == 0)
            st.append(f"{k}: nu {int(nus[k][t_])} {cl}")
        lines.append(f"s = {s} twin i = {i}, w = {w[t_]:.4f}: " + "; ".join(st))
        print(f"   low-weight twin i = {i}, w = {w[t_]:.4f}; stripes (classes of t) under rows {rows[0]}..{rows[5]}: " +
              "; ".join(st[:6]))
open("C:/dev/clean/work/R1/s26_lowtwins.txt", "w").write("\n".join(lines) + "\n")
print(f"nu formula against direct count (s = 13): mismatches {bad_formula}")
print(f"pooled: top decile twins {pooled_top} (model {pooled_top_e:.1f}), bottom decile {pooled_bot} (model {pooled_bot_e:.1f}); "
      f"ratio {pooled_top / max(1, pooled_bot):.3f} (model {pooled_top_e / pooled_bot_e:.3f})")

# T2: the actual phase of the smallest row above s
print("--- T2 ---")
for s in (13, 17, 19):
    PS, X, half, home, cnt, first, R = period(s)
    L = len(home)
    ii = np.arange(-half, half + 1, dtype=np.int64)
    sd = np.zeros(L, dtype=bool)
    a = 1
    while (a * a - 1) // 6 <= half:
        if a % 6 in (1, 5) and math.gcd(a, PS) == 1:
            sd[(1 - a * a) // 6 + half] = True
        a += 1
    cols = home & ~sd
    rows = [int(k) for k in PR if s < k <= 97]
    logw = np.zeros(L)
    nu1 = None
    for k in rows:
        qr = np.full(k, -1, dtype=np.int64)
        for c in range(1, k):
            qr[c * c % k] = 1
        qr[0] = 0
        nu = 2 + qr[(-(6 * ii + 1)) % k] + qr[(-(6 * ii - 1)) % k]
        if k == rows[0]:
            nu1 = nu
            k1 = k
        else:
            logw += np.log(1 - nu / k)
    ck = 36 * PS * PS % k1
    hit1 = (((X + 6 * ii + 1) % k1) == 0) | (((X + 6 * ii - 1) % k1) == 0)
    w_act = np.exp(logw) * (~hit1)
    idx = np.nonzero(cols)[0]
    tw = cnt[idx] == 0
    scale = tw.sum() / w_act[idx].sum()
    sq = {c * c % k1 for c in range(1, k1)}
    print(f"s = {s}, k1 = {k1}: c = {ck}; c - 2 = {(ck - 2) % k1} ({'square' if (ck - 2) % k1 in sq else 'non-square'}), "
          f"c + 2 = {(ck + 2) % k1} ({'square' if (ck + 2) % k1 in sq else 'non-square'})")
    for v in range(5):
        st = idx[nu1[idx] == v]
        if len(st) == 0:
            continue
        o = int((cnt[st] == 0).sum())
        e = float(w_act[st].sum() * scale)
        p = e / len(st)
        sdv = math.sqrt(len(st) * p * (1 - p)) if 0 < p < 1 else 1.0
        print(f"   nu = {v}: columns {len(st)}, struck by k1 at t = 1: {int(hit1[st].sum())}; twins {o}, actual-phase model {e:.1f}, z {(o - e) / sdv:+.2f}")
