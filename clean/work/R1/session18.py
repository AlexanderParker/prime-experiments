"""Session 18: the two-tooth machine (T1 census) and the walk's statement W_q (T2)."""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(40000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def is_prime(n):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def first_twin(h, cap=10 ** 7):
    j = 0
    while j < cap:
        x = h * h + 6 * j
        if is_prime(x) and is_prime(x - 2):
            return j
        j += 1
    return None


if which == "t1":
    res = {}
    for h in [q for q in P if 5 <= q <= 30000]:
        L = (NXT[h] ** 2 - h * h) // 6
        t = first_twin(h)
        res[h] = (t, L)
    json.dump(res, open("C:/dev/clean/work/R1/s18_first.json", "w"))
    empty = [h for h, (t, L) in res.items() if t >= L]
    print("empty twin stretches:", empty)
    rat = sorted(((t / L, h, t, L) for h, (t, L) in res.items()), reverse=True)
    print("largest t/L:", [(round(a, 3), h, t, L) for a, h, t, L in rat[:12]])
    print("largest t/L with h >= 1000:", [(round(a, 3), h, t, L) for a, h, t, L in rat if h >= 1000][:5])
    print("t(h) >= 2 for h >= 7:", all(t >= 2 for h, (t, L) in res.items() if h >= 7))
    dist = Counter(t for h, (t, L) in res.items())
    n = len(res)
    print(f"h counted: {n}; t = 2 at {dist[2]} ({dist[2] / n:.3f}); largest t: {max(t for t, L in res.values())} at "
          f"{[h for h, (t, L) in res.items() if t == max(tt for tt, LL in res.values())]}")
    print("most common t:", dist.most_common(15))

if which == "t2":
    res = {int(h): v for h, v in json.load(open("C:/dev/clean/work/R1/s18_first.json")).items()}

    def free(y, q):
        if is_prime(y):
            return y > q
        nq = NXT[q] if q in NXT else q + 1
        if y < nq * nq:
            return False
        return all(y % k for k in P if 5 <= k <= q)

    def t_gq(g, q, cap):
        for t in range(0, cap + 1):
            x = g * g + 6 * t
            if free(x, q) and free(x - 2, q):
                return t
        return None

    QS = [q for q in P if 11 <= q <= 20000]
    Tq = {}
    land = {}
    for q in QS:
        gears = [g for g in P if g * g > q and g <= q]
        best = None
        lg = []
        for g in gears:
            cap = 30 if best is None else best
            t = t_gq(g, q, cap)
            if t is None:
                continue
            if best is None or t < best:
                best, lg = t, [g]
            elif t == best:
                lg.append(g)
        Tq[q] = best
        land[q] = lg
    dist = Counter(Tq.values())
    print("T(q) distribution:", dict(sorted(dist.items())), "; q with T(q) = 1:", [q for q in QS if Tq[q] == 1],
          "; q >= 29 with T(q) > 2:", [q for q in QS if q >= 29 and Tq[q] > 2])
    print("landing gears at T(q), first examples:", [(q, Tq[q], land[q][:6], len(land[q])) for q in QS[:12]])
    firsts = [min(land[q]) for q in QS if q >= 29]
    print("first landing gear above sqrt q (q >= 29), distinct values:", sorted(set(firsts))[:40], "...")
    # class rule for offset-2 landings over all gears <= 20000 (twin at x = g^2 + 12)
    g2 = [g for g in P if 7 <= g <= 20000 and is_prime(g * g + 12) and is_prime(g * g + 10)]
    bad = [g for g in g2 if g % 7 not in (1, 6) or g % 11 in (1, 10) or g % 13 in (1, 12, 4, 9)]
    print(f"gears <= 20000 landing at offset 2: {len(g2)}; outside the classes of rows 7, 11, 13: {len(bad)}")
    # the necessary class rule per small row for offset 2
    for k in [q for q in P if 5 <= q <= 43]:
        cls = sorted(c for c in range(1, k) if (c * c + 12) % k in (0, 2))
        print(f"   offset 2, row {k}: classes of g struck {cls}" + ("  (island)" if not cls else ""))
    # islands and w(t) for t = 1..30
    rows = [q for q in P if 5 <= q <= 23]
    w = {}
    isl = {}
    for t in range(1, 31):
        prod = 1.0
        il = []
        for k in rows:
            n = sum(1 for c in range(1, k) if (c * c + 6 * t) % k in (0, 2))
            prod *= 1 - n / (k - 1)
            if n == 0:
                il.append(k)
        w[t] = prod
        isl[t] = il
    rank = sorted(w, key=lambda t: -w[t])
    print("w(t), rows 5..23, top ten:", [(t, round(w[t], 4), isl[t]) for t in rank[:10]])
    print("w for 2, 10, 17:", [(t, round(w[t], 4), isl[t], rank.index(t) + 1) for t in (2, 10, 17)])
    tg = Counter(res[g][0] for g in res if 7 <= g <= 20000 and res[g][0] <= 30)
    print("first open offsets t(g), g in [7, 20000], counts for t <= 30 (top 12):", tg.most_common(12))
    # within machines: offsets at which some gear of (sqrt q, q] lands, the record claim {2, 10, 17}
    miss = [q for q in QS if not any(t_gq(g, q, 17) in (2, 10, 17) or
                                      any(free(g * g + 6 * t, q) and free(g * g + 6 * t - 2, q) for t in (2, 10, 17))
                                      for g in P if g * g > q and g <= q)]
    print("machines q in [11, 20000] with no gear landing at 2, 10 or 17:", miss[:20], len(miss))
    json.dump({"T": Tq, "land": land}, open("C:/dev/clean/work/R1/s18_walk.json", "w"))
