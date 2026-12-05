"""Session 22. T1: home-rich twin rows. T2: the primorial flip in two teeth."""
import json
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

src = open("C:/dev/clean/work/R1/session18.py", encoding="utf-8").read()
exec(src[src.index("def is_prime"):src.index("def first_twin")])
which = sys.argv[1]
ISP = sieve(400000)
P = [int(x) for x in np.nonzero(ISP)[0]]


def twin_row_stretch(h):
    """Home struck, other struck (incl. row h), open columns of the twin row h = 6n - 1."""
    n = (h + 1) // 6
    L = 4 * n
    N36 = 36 * n * n
    home = np.zeros(L, dtype=bool)
    other = np.zeros(L, dtype=bool)
    for k in P:
        if k < 5:
            continue
        if k > h:
            break
        inv6 = pow(6, -1, k)
        mark = np.zeros(L, dtype=bool)
        for t in (1, -1):
            a0 = (((-N36 - t) * inv6) % k + 2 * n) % k
            mark[a0::k] = True
        if n % k == 0 and k < h:
            home |= mark
        else:
            other |= mark
    return n, L, home, other


if which == "t1":
    rows = [h for h in P if 5 <= h <= 200000 and h + 2 < len(ISP) and ISP[h + 2]]
    res = {}
    bad = 0
    for h in rows:
        n = (h + 1) // 6
        hr = [k for k in P if 5 <= k < h and n % k == 0]
        n_, L, home, other = twin_row_stretch(h)
        opens = int((~(home | other)).sum())
        rec = {"n": n, "L": L, "home_rows": hr, "open": opens, "open_share": opens / L}
        if n % 35 == 0:
            frac = 1.0
            for k in hr:
                frac *= 1 - 2 / k
            left = int((~home).sum())
            bad += abs(left - L * frac) > 1e-6
            rec.update({"home_struck": int(home.sum()), "home_left": left, "formula_left": L * frac,
                        "other_on_left": int((other & ~home).sum()), "home_only": int((home & ~other).sum())})
        res[h] = rec
    json.dump(res, open("C:/dev/clean/work/R1/s22_home.json", "w"))
    rich = [h for h in res if res[h]["n"] % 35 == 0]
    rich3 = [h for h in rich if res[h]["n"] % 385 == 0]
    print(f"twin rows to 200,000: {len(rows)}; with 35 | n: {len(rich)}; with 385 | n: {len(rich3)} {rich3}")
    print(f"home-left count against the formula: mismatches {bad}")
    for h in rich3 + rich[:6]:
        r = res[h]
        print(f"   h = {h}, n = {r['n']}, home rows {r['home_rows']}: columns {r['L']}, home struck {r['home_struck']}, "
              f"left {r['home_left']} (formula {r['formula_left']:.1f}), other rows strike {r['other_on_left']} of the left, "
              f"open {r['open']}, closed only by home rows {r['home_only']}")
    # open share against other twin rows of similar size
    ratios = []
    for h in rich:
        peers = [res[g]["open_share"] for g in res if g not in rich and 0.8 * h <= g <= 1.25 * h]
        if peers:
            ratios.append(res[h]["open_share"] / (sum(peers) / len(peers)))
    print(f"open share of 35 | n rows / mean of other twin rows within 25%: mean {sum(ratios) / len(ratios):.3f}, "
          f"min {min(ratios):.3f}, max {max(ratios):.3f} over {len(ratios)}")
    ho = [res[h]["home_only"] / res[h]["home_struck"] for h in rich]
    print(f"share of home strikes that only home rows make: mean {sum(ho) / len(ho):.4f}, max {max(ho):.4f}")

if which == "t2":
    def Ps(s):
        r = 1
        for k in P:
            if 5 <= k <= s:
                r *= k
        return r
    # Statement B check: stripes against direct division
    bad = tot = 0
    for s in (5, 7, 11):
        PS = Ps(s)
        for i0 in range(-200, 201):
            if math.gcd(6 * i0 + 1, PS) != 1 or math.gcd(6 * i0 - 1, PS) != 1:
                continue
            for k in [p for p in P if s < p <= 400]:
                inv = pow(36 * PS * PS, -1, k)
                cls = set()
                for e in (1, -1):
                    a = (-(6 * i0 + e) * inv) % k
                    cls |= {t for t in range(k) if t * t % k == a}
                for t in range(1, 120):
                    M = 6 * PS * t
                    direct = (M * M + 6 * i0 + 1) % k == 0 or (M * M + 6 * i0 - 1) % k == 0
                    tot += 1
                    bad += direct != (t % k in cls)
    print(f"stripe classes against direct division: {tot} cases, mismatches {bad}")
    # home rows: struck exactly when k | 6i +- 1, for every t
    badh = 0
    for s in (5, 7, 11):
        PS = Ps(s)
        for t in range(1, 30):
            M = 6 * PS * t
            for i in range(-300, 301):
                for k in [p for p in P if 5 <= p <= s]:
                    a = (M * M + 6 * i + 1) % k == 0 or (M * M + 6 * i - 1) % k == 0
                    b = (6 * i + 1) % k == 0 or (6 * i - 1) % k == 0
                    badh += a != b
    print(f"home rows of P_s against the small-number pattern: mismatches {badh}")
    QS = [q for q in P if 31 <= q <= 20000]
    least = {}
    for q in QS:
        s = max(p for p in (5, 7, 11, 13) if 6 * Ps(p) <= q)
        PS = Ps(s)
        half = (PS - 1) // 2
        I0 = [i for i in range(-half, half + 1) if math.gcd(6 * i + 1, PS) == 1 and math.gcd(6 * i - 1, PS) == 1]
        Tq = q // (6 * PS)
        found = None
        for t in range(1, Tq + 1):
            M2 = (6 * PS * t) ** 2
            hits = [i for i in I0 if M2 + 6 * i - 1 > q and M2 + 6 * i + 1 <= q * q
                    and is_prime(M2 + 6 * i - 1) and is_prime(M2 + 6 * i + 1)]
            if hits:
                found = (t, hits)
                break
        least[q] = (s, PS, Tq, found)
    none = [q for q in QS if least[q][3] is None]
    dist = Counter(least[q][3][0] for q in QS if least[q][3])
    print(f"primes q in [31, 20000]: {len(QS)}; no t within M^2 <= q^2: {len(none)} {none[:40]}")
    print("least t distribution:", dict(sorted(dist.items())))
    for s in (5, 7, 11):
        sel = [q for q in QS if least[q][0] == s]
        ok = [q for q in sel if least[q][3]]
        d1 = sum(1 for q in ok if least[q][3][0] == 1)
        print(f"   s = {s} (P_s = {Ps(s)}, home-open columns per t {len([i for i in range(-(Ps(s) - 1) // 2, (Ps(s) - 1) // 2 + 1) if math.gcd(36 * i * i - 1, Ps(s)) == 1])}): "
              f"q {len(sel)}, found {len(ok)}, least t = 1 at {d1}; largest least t {max((least[q][3][0] for q in ok), default=None)}; "
              f"record bound (q^2 - 1)/(2 P_s) at the smallest q: {(sel[0] ** 2 - 1) // (2 * Ps(s)) if sel else None}")
    json.dump({q: [least[q][0], least[q][2], least[q][3]] for q in QS}, open("C:/dev/clean/work/R1/s22_flip.json", "w"))

if which == "t3":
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
    for s in (7, 11, 13, 17, 19):
        PS = 1
        for k in P:
            if 5 <= k <= s:
                PS *= k
        X = (6 * PS) ** 2
        half = (PS - 1) // 2
        hits = []
        H = 0
        for i in range(-half, half + 1):
            a, b = 6 * i - 1, 6 * i + 1
            if math.gcd(a, PS) != 1 or math.gcd(b, PS) != 1:
                continue
            H += 1
            if mr(X + a) and mr(X + b):
                hits.append(i)
        near = min(hits, key=abs) if hits else None
        print(f"s = {s}: P_s = {PS}, centre (6 P_s)^2 = {X}, home-open columns {H}, twin columns {len(hits)}, nearest i {near}", flush=True)
