"""Session 25. T1: SD columns and corrected counts. T2: empty centres of level 5 (columns +-2)."""
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
src23 = open("C:/dev/clean/work/R1/session23.py", encoding="utf-8").read()
sys.argv_saved = sys.argv
WHICH = sys.argv[1]
sys.argv = ["x", "none"]
exec(src23[: src23.index('if which == "t1":')])
src24 = open("C:/dev/clean/work/R1/session24.py", encoding="utf-8").read()
exec(src24[src24.index("def leg"): src24.index('if which == "t1":')])
which = WHICH


def sd_columns(s):
    PS = Ps(s)
    half = (PS - 1) // 2
    out = []
    a = 1
    while (a * a - 1) // 6 <= half:
        if a % 6 in (1, 5) and math.gcd(a, PS) == 1 and math.gcd(2 - a * a, PS) == 1:
            out.append(((1 - a * a) // 6, a))
        a += 1
    return out


if which == "t1":
    for s in (5, 7, 11, 13, 17, 19):
        print(f"s = {s}: P_s = {Ps(s)}, SD columns {len(sd_columns(s))}: {sd_columns(s)[:8]}", flush=True)
    # struck at every t
    bad = 0
    for s in (5, 7, 11, 13):
        PS = Ps(s)
        for i, a in sd_columns(s):
            for t in range(1, 2001):
                M = 6 * PS * t
                y = M * M + 6 * i - 1
                if y != (M - a) * (M + a) or mr(y):
                    bad += 1
    print("SD columns open or not equal to (M - a)(M + a) at some t <= 2000:", bad)
    # session 23 statistics without SD columns
    for s in SCALES:
        PS, X, half, home, cnt, first, R = period(s)
        sd = np.zeros(len(home), dtype=bool)
        for i, a in sd_columns(s):
            sd[i + half] = True
        H0 = int(home.sum())
        h2 = home & ~sd
        tw_sd = int((sd & (cnt == 0)).sum())
        rows_above = [int(k) for k in PR if s < k <= R]
        surv = 1.0
        f0 = Counter(int(v) for v in first[home])
        f1 = Counter(int(v) for v in first[h2])
        print(f"s = {s}: home-open {H0} -> {int(h2.sum())} without SD ({int(sd.sum())} SD); SD twins {tw_sd}; "
              f"mean strikers {float(cnt[home].mean()):.4f} -> {float(cnt[h2].mean()):.4f}; first striker (5 smallest): "
              + ", ".join(f"{k}: {f0[k]} -> {f1[k]}" for k in rows_above[:5]), flush=True)


def sqrt_mod(a, p):
    a %= p
    if a == 0:
        return [0]
    if pow(a, (p - 1) // 2, p) != 1:
        return []
    if p % 4 == 3:
        r = pow(a, (p + 1) // 4, p)
        return sorted({r, p - r})
    q, s_ = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s_ += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t_, r = s_, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t_ != 1:
        i, tt = 0, t_
        while tt != 1:
            tt = tt * tt % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t_, r = i, b * b % p, t_ * b * b % p, r * b % p
    return sorted({r, p - r})


if which == "t2":
    T = 323322
    cs = {"A": 11, "B": 13, "C": -13, "D": -11}  # +2: A, B; -2: C, D
    struck = {m: np.zeros(T + 1, dtype=bool) for m in cs}
    first = {m: np.zeros(T + 1, dtype=np.int64) for m in cs}
    stripes = {}
    Rmax = math.isqrt(900 * T * T + 13) + 1
    for k in PR:
        if k < 7:
            continue
        if k > Rmax:
            break
        k = int(k)
        inv = pow(900, -1, k)
        st = {}
        for m, c in cs.items():
            roots = sqrt_mod(-c * inv, k)
            st[m] = roots
            for r in roots:
                t0 = r if r > 0 else k
                # first t in the class with 900 t^2 + c > k (k a proper divisor)
                while 900 * t0 * t0 + c <= k:
                    t0 += k
                if t0 > T:
                    continue
                struck[m][t0::k] = True
                v = first[m][t0::k]
                v[v == 0] = k
        if k <= 97:
            stripes[k] = st
    tt = np.arange(T + 1, dtype=np.int64)
    bad = 0
    for t in range(1, T + 1):
        if t % 7 == 0 or t < 400:
            X = 900 * t * t
            for m, c in cs.items():
                bad += struck[m][t] == mr(X + c)
    print(f"stripes against primality (t < 400 and t = 0 mod 7): mismatches {bad}", flush=True)
    plus = ~(struck["A"] | struck["B"])
    minus = ~(struck["C"] | struck["D"])
    plus[0] = minus[0] = False
    emp = ~plus & ~minus
    emp[0] = False
    n_emp = int(emp[1:].sum())
    pp, pm, pb = plus[1:].mean(), minus[1:].mean(), (plus & minus)[1:].mean()
    print(f"centres {T}; column +2 open {int(plus.sum())} ({pp:.4f}), -2 open {int(minus.sum())} ({pm:.4f}), both {int((plus & minus).sum())}; "
          f"empty {n_emp} ({n_emp / T:.4f})", flush=True)
    # first strikers at empty centres
    f2 = Counter(min(int(first['A'][t]) or 10**9, int(first['B'][t]) or 10**9) for t in range(1, T + 1) if emp[t])
    f_2 = Counter(min(int(first['C'][t]) or 10**9, int(first['D'][t]) or 10**9) for t in range(1, T + 1) if emp[t])
    print("first striker of column +2 at empty centres (top 8):", f2.most_common(8))
    print("first striker of column -2 at empty centres (top 8):", f_2.most_common(8))
    # repetition test by type
    types = {"both": [0, 0.0, 0.0], "plus only": [0, 0.0, 0.0], "minus only": [0, 0.0, 0.0], "neither": [0, 0.0, 0.0]}
    for k, st in stripes.items():
        Sp = set(st["A"]) | set(st["B"])
        Sm = set(st["C"]) | set(st["D"])
        Su = Sp | Sm
        for c in range(k):
            sel = (tt[1:] % k) == c
            N = int(sel.sum())
            obs = int(emp[1:][sel].sum())
            Pp = 0.0 if c in Sp else pp / (1 - len(Sp) / k)
            Pm = 0.0 if c in Sm else pm / (1 - len(Sm) / k)
            Pb = 0.0 if c in Su else pb / (1 - len(Su) / k)
            pe = 1 - Pp - Pm + Pb
            ty = "both" if (c in Sp and c in Sm) else ("plus only" if c in Sp else ("minus only" if c in Sm else "neither"))
            types[ty][0] += obs
            types[ty][1] += N * pe
            types[ty][2] += N * pe * (1 - pe)
    for ty, (o, e, v) in types.items():
        print(f"   type {ty}: empty observed {o}, product model {e:.1f}, z {(o - e) / math.sqrt(v) if v > 0 else 0:+.2f}")
    json.dump({"T": T, "empty": n_emp, "plus_open": int(plus.sum()), "minus_open": int(minus.sum())}, open("C:/dev/clean/work/R1/s25_level5.json", "w"))
