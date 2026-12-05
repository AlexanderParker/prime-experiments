"""Session 20: R.9.3 at its smallest margins (T1)."""
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

ISP = sieve(40000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def factor(n):
    f = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


d = {int(h): v for h, v in json.load(open("C:/dev/clean/work/R1/s19_segment.json")).items()}
rank = sorted(d, key=lambda h: (d[h]["A"] / d[h]["bound"], h))
top = rank[:10]
print("ten smallest margins (h, |A|, B, ratio, g, L):",
      [(h, d[h]["A"], d[h]["bound"], round(d[h]["A"] / d[h]["bound"], 2), NXT[h] - h, d[h]["L"]) for h in top])
g2 = [h for h in d if NXT[h] - h == 2]
print("twin rows with B != 2:", [h for h in g2 if d[h]["bound"] != 2 and h >= 5])
lvl_most = Counter()
for h in top:
    hp = NXT[h]
    rows = [k for k in P if 5 <= k < h]
    cols = range((h * h - 1) // 6, (hp * hp - 1) // 6)
    strikes = Counter()
    lb = Counter()
    opens = []
    for c in cols:
        x = 6 * c + 1
        if x < h * h:
            continue
        hit = [k for k in rows if x % k in (0, 2)]
        for k in hit:
            strikes[k] += 1
        if len(hit) == 1:
            lb[hit[0]] += 1
        if not hit:
            opens.append((c, x - 2, factor(x - 2), x, factor(x)))

    def level(k):
        return h // k

    bylev_s = defaultdict(int)
    bylev_l = defaultdict(int)
    for k, n in strikes.items():
        bylev_s[level(k)] += n
    for k, n in lb.items():
        bylev_l[level(k)] += n
    totlb = sum(lb.values())
    top_lev = max(bylev_l, key=lambda m: bylev_l[m]) if bylev_l else None
    lvl_most[top_lev] += 1
    print(f"\nh = {h}, h' = {hp}, g = {hp - h}, h^2 mod 5, 7, 11, 13 = {[h * h % k for k in (5, 7, 11, 13)]}, "
          f"columns {len(cols)}, open {len(opens)}")
    for c, a, fa, b, fb in opens:
        print(f"   open c = {c}: {a} = {'*'.join(map(str, fa))}, {b} = {'*'.join(map(str, fb))}")
    print("   strikes by row (top 6):", strikes.most_common(6))
    print("   load-bearing closures by row:", sorted(lb.items()), f"(total {totlb})")
    print("   load-bearing by level m = floor(h/k):", dict(sorted(bylev_l.items())),
          "; phases h mod k of the load-bearing rows:", {k: h % k for k in sorted(lb)})
    print("   strikes by level:", dict(sorted(bylev_s.items())))
print("\nlevel carrying the most load-bearing closures, over the ten:", dict(lvl_most))
