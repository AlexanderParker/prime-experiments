"""Session 24. T1: neighbours of the twins of a period. T2: flip back on partial primorials."""
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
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


def leg(a, k):
    a %= k
    if a == 0:
        return 0
    return 1 if pow(a, (k - 1) // 2, k) == 1 else -1


def mr(n):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, s_ = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s_ += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s_ - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


if which == "t1":
    tot = {"tw": 0, "tw_both": 0, "ct": 0, "ct_both": 0}
    n1 = n2 = n2tot = 0
    c9rows = Counter()
    for s in (11, 13, 17):
        PS = Ps(s)
        X = 36 * PS * PS
        half = (PS - 1) // 2
        L = 2 * half + 1
        R = math.isqrt(X + 3 * PS)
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
        strikers = defaultdict(list)  # index -> list of (k, member sign)
        for k in PR:
            if k <= s:
                continue
            if k > R:
                break
            k = int(k)
            inv6 = pow(6, -1, k)
            for e in (1, -1):
                a0 = (((-X - e) * inv6) % k + half) % k
                for a in range(a0, L, k):
                    if home[a]:
                        strikers[a].append((k, e))
        ho = [int(a) for a in np.nonzero(home)[0]]
        pos = {a: n for n, a in enumerate(ho)}

        def neighbours(a):
            n = pos[a]
            return [ho[m] for m in (n - 1, n + 1) if 0 <= m < len(ho)]

        def island(k, i):
            return leg(-(6 * i + 1), k) == -1 and leg(-(6 * i - 1), k) == -1

        twins = [a for a in ho if not strikers[a]]
        for a in ho:
            nb = neighbours(a)
            if len(nb) < 2:
                continue
            i0 = a - half
            ok = []
            for b in nb:
                d = b - a
                sts = strikers[b]
                for k, e in sts:
                    if d % k == 0:
                        n1 += not strikers[a] and True
                    if not strikers[a]:
                        if (6 * d - 2) % k == 0:
                            n2tot += 1
                            n2 += e != 1
                            c9rows[k] += 1
                        if (6 * d + 2) % k == 0:
                            n2tot += 1
                            n2 += e != -1
                            c9rows[k] += 1
                ok.append(any(island(k, i0) for k, e in sts))
            both = all(ok)
            if not strikers[a]:
                tot["tw"] += 1
                tot["tw_both"] += both
            else:
                tot["ct"] += 1
                tot["ct_both"] += both
        print(f"s = {s}: home-open {len(ho)}, twins {len(twins)}; running: twins with both neighbours struck by island rows "
              f"{tot['tw_both']} of {tot['tw']}; control {tot['ct_both']} of {tot['ct']}", flush=True)
        ex = twins[:3]
        for a in ex:
            i0 = a - half
            print(f"   twin i0 = {i0}: neighbours " + "; ".join(
                f"i = {b - half} (d = {b - a}): strikers {[(k, '+' if e == 1 else '-', 'island' if island(k, i0) else '') for k, e in strikers[b]]}"
                for b in neighbours(a)))
    rt = tot["tw_both"] / tot["tw"]
    rc = tot["ct_both"] / tot["ct"]
    sd = math.sqrt(rc * (1 - rc) / tot["tw"])
    print(f"N1 exceptions {n1}; N2 strikes by C9-2 rows {n2tot}, on the excluded member {n2}; C9-2 rows seen {dict(c9rows)}")
    print(f"share with both neighbours struck by island rows of the twin's column: twins {rt:.4f} ({tot['tw_both']}/{tot['tw']}), "
          f"control {rc:.4f} ({tot['ct_both']}/{tot['ct']}), ratio {rt / rc:.3f}, z {(rt - rc) / sd:+.2f}")

if which == "t2":
    NEXT = {11: 13, 13: 17, 17: 19}
    out = {}
    for s in (11, 13, 17):
        lo, hi = 6 * Ps(s) + 1, 6 * Ps(NEXT[s])
        q_lo = next(q for q in range(lo, hi) if ISP[q])
        q_hi = next(q for q in range(hi - 1, lo, -1) if ISP[q])
        for q in (q_lo, q_hi):
            for r in [int(k) for k in PR if 5 <= k < s]:
                PRr = Ps(r)
                half = (PRr - 1) // 2
                I0 = [i for i in range(-half, half + 1) if math.gcd(6 * i + 1, PRr) == 1 and math.gcd(6 * i - 1, PRr) == 1]
                t = 1
                res = []
                while True:
                    X = (6 * PRr * t) ** 2
                    if X + 3 * PRr - 2 > q * q:
                        break
                    if X - 3 * PRr + 2 > q:
                        hit = sum(1 for i in I0 if mr(X + 6 * i - 1) and mr(X + 6 * i + 1))
                        res.append((t, hit))
                    t += 1
                n = len(res)
                full = sum(1 for _, h in res if h > 0)
                # independence: consecutive pairs both empty, against local empty shares (blocks of 200 centres)
                emp = [1 if h == 0 else 0 for _, h in res]
                B = 200
                obs = exp = var = 0.0
                for b0 in range(0, n, B):
                    blk = emp[b0:b0 + B]
                    e = sum(blk) / len(blk)
                    for j in range(len(blk) - 1):
                        obs += blk[j] * blk[j + 1]
                        exp += e * e
                        var += e * e * (1 - e * e)
                z = (obs - exp) / math.sqrt(var) if var > 0 else 0.0
                print(f"s = {s}, q = {q}, level r = {r} (P_r = {PRr}, {len(I0)} home-open columns): centres {n}, "
                      f"with a twin {full} ({full / n:.3f}); consecutive both empty {int(obs)} vs {exp:.1f} (z {z:+.2f}); "
                      f"first centres {res[:3]}", flush=True)
                out[f"{s}/{q}/{r}"] = {"centres": n, "full": full, "pairs_obs": obs, "pairs_exp": exp}
    json.dump(out, open("C:/dev/clean/work/R1/s24_levels.json", "w"))


if which == "t1sd":
    tot = {"tw": 0, "tw_both": 0, "ct": 0, "ct_both": 0}
    n1 = n2 = n2tot = 0
    c9rows = Counter()
    for s in (11, 13, 17):
        PS = Ps(s)
        X = 36 * PS * PS
        half = (PS - 1) // 2
        L = 2 * half + 1
        R = math.isqrt(X + 3 * PS)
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
        for a_ in range(1, 10 ** 6):
            if (a_ * a_ - 1) // 6 > half:
                break
            if a_ % 6 in (1, 5) and math.gcd(a_, PS) == 1:
                home[(1 - a_ * a_) // 6 + half] = False
        strikers = defaultdict(list)  # index -> list of (k, member sign)
        for k in PR:
            if k <= s:
                continue
            if k > R:
                break
            k = int(k)
            inv6 = pow(6, -1, k)
            for e in (1, -1):
                a0 = (((-X - e) * inv6) % k + half) % k
                for a in range(a0, L, k):
                    if home[a]:
                        strikers[a].append((k, e))
        ho = [int(a) for a in np.nonzero(home)[0]]
        pos = {a: n for n, a in enumerate(ho)}

        def neighbours(a):
            n = pos[a]
            return [ho[m] for m in (n - 1, n + 1) if 0 <= m < len(ho)]

        def island(k, i):
            return leg(-(6 * i + 1), k) == -1 and leg(-(6 * i - 1), k) == -1

        twins = [a for a in ho if not strikers[a]]
        for a in ho:
            nb = neighbours(a)
            if len(nb) < 2:
                continue
            i0 = a - half
            ok = []
            for b in nb:
                d = b - a
                sts = strikers[b]
                for k, e in sts:
                    if d % k == 0:
                        n1 += not strikers[a] and True
                    if not strikers[a]:
                        if (6 * d - 2) % k == 0:
                            n2tot += 1
                            n2 += e != 1
                            c9rows[k] += 1
                        if (6 * d + 2) % k == 0:
                            n2tot += 1
                            n2 += e != -1
                            c9rows[k] += 1
                ok.append(any(island(k, i0) for k, e in sts))
            both = all(ok)
            if not strikers[a]:
                tot["tw"] += 1
                tot["tw_both"] += both
            else:
                tot["ct"] += 1
                tot["ct_both"] += both
        print(f"s = {s}: home-open {len(ho)}, twins {len(twins)}; running: twins with both neighbours struck by island rows "
              f"{tot['tw_both']} of {tot['tw']}; control {tot['ct_both']} of {tot['ct']}", flush=True)
        ex = twins[:3]
        for a in ex:
            i0 = a - half
            print(f"   twin i0 = {i0}: neighbours " + "; ".join(
                f"i = {b - half} (d = {b - a}): strikers {[(k, '+' if e == 1 else '-', 'island' if island(k, i0) else '') for k, e in strikers[b]]}"
                for b in neighbours(a)))
    rt = tot["tw_both"] / tot["tw"]
    rc = tot["ct_both"] / tot["ct"]
    sd = math.sqrt(rc * (1 - rc) / tot["tw"])
    print(f"N1 exceptions {n1}; N2 strikes by C9-2 rows {n2tot}, on the excluded member {n2}; C9-2 rows seen {dict(c9rows)}")
    print(f"share with both neighbours struck by island rows of the twin's column: twins {rt:.4f} ({tot['tw_both']}/{tot['tw']}), "
          f"control {rc:.4f} ({tot['ct_both']}/{tot['ct']}), ratio {rt / rc:.3f}, z {(rt - rc) / sd:+.2f}")

