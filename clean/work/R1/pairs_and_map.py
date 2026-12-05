"""R.3.1 worked instance of the map at h = 23; R.2.2 pairs of rows."""
import sys
from math import isqrt

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve, teeth  # noqa: E402

isp = sieve(10 ** 6)
P = [i for i in range(2, 2000) if isp[i]]


def struck(h, p):
    return (p * (6 * p - 1) * (6 * p + 1)) % h == 0


def c_of(h):
    return (h + 1) // 6 if h % 6 == 5 else (h - 1) // 6


# ---------------- map, h = 23
h, hn = 23, 29
lo, hi = -(-(h * h - 1) // 6), (hn * hn - 2) // 6
below = [k for k in P if k < h]
M = 1
for k in below:
    M *= k
print(f"h = {h}: stretch p in [{lo}, {hi}] ({hi - lo + 1} positions), members [{6*lo-1}, {6*hi+1}];"
      f" rows below: {below}, period {M}; stretch sits at residues {lo}..{hi} of that period")
opn_below = [p for p in range(lo, hi + 1) if not any(struck(k, p) for k in below)]
Nh = [(p, v, v // h) for p in range(lo, hi + 1) for v in (6 * p - 1, 6 * p + 1)
      if v % h == 0 and isp[v // h] and h < v // h and v < hn * hn]
gc = [p for p in range(lo, hi + 1) if isp[p] and isp[6 * p - 1] and isp[6 * p + 1]]
row_h = [p for p in range(lo, hi + 1) if struck(h, p)]
print("  open under rows below 23:", opn_below)
print("  row 23 strikes in the stretch:", [(p, [k for k in below if struck(k, p)]) for p in row_h])
print("  N_23 (6p -+ 1 = 23 m, m prime, 23 < m < 841/23):", Nh,
      "struck below by", [[k for k in below if struck(k, p)] for p, _, _ in Nh])
print("  open gear columns in the stretch:", gc, "equal to open-below minus N:",
      gc == [p for p in opn_below if p not in {x[0] for x in Nh}])
# who strikes each position of the stretch first (smallest row)
first = {}
for p in range(lo, hi + 1):
    ks = [k for k in below + [h] if struck(k, p)]
    first[p] = ks[0] if ks else None
from collections import Counter  # noqa: E402
print("  first striker counts:", sorted(Counter(first.values()).items(), key=lambda x: (x[0] is None, x[0] or 0)))
# the same window seen in the lower machine at the origin side (mirror): residues -hi..-lo
mir = [p for p in range(lo, hi + 1) if not any(struck(k, -p) for k in below)]
print("  mirror check (open below at -p equals open below at p):", mir == opn_below)

# ---------------- pairs of rows
def longest_run(h, k):
    T = hk = h * k
    s = [struck(h, p) or struck(k, p) for p in range(T)]
    best = 0
    # cyclic: scan two periods
    cur = 0
    where = None
    for i in range(2 * T):
        if s[i % T]:
            cur += 1
            if cur > best:
                best, where = cur, i - cur + 1
        else:
            cur = 0
    return min(best, T), where % T if where is not None else None


def pred(h, k):
    ch, ck = c_of(h), c_of(k)
    if {h, k} == {11, 13}:
        return 6
    if ch >= 3 and ck >= 3:
        return 2
    if (ch == 2 and ck >= 3) or (ck == 2 and ch >= 3):
        return 3
    if ch == 1 and ck == 1:
        return None
    if ch == 1 or ck == 1:
        o = k if ch == 1 else h
        co = c_of(o)
        return 5 if (4 % o) in {co % o, (-co) % o, (2 * co) % o, (-2 * co) % o} else 4
    return None


rows = [p for p in P if 5 <= p <= 300]
bad, table = [], {}
for i, h in enumerate(rows):
    for k in rows[i + 1:]:
        L, w = longest_run(h, k)
        table[(h, k)] = (L, w)
        if pred(h, k) is not None and pred(h, k) != L:
            bad.append((h, k, L, pred(h, k)))
print("pairs tested:", len(table), "off the predicted rule:", len(bad), bad[:30])
print("(5,7):", table[(5, 7)], " (11,13):", table[(11, 13)], " (5,11):", table[(5, 11)],
      " (5,23):", table[(5, 23)], " (7,23):", table[(7, 23)], " (11,17):", table[(11, 17)],
      " (17,19):", table[(17, 19)])
from collections import Counter as C2  # noqa: E402
print("distribution of L:", sorted(C2(v[0] for v in table.values()).items()))
for (h, k), (L, w) in table.items():
    if L >= 5:
        print("  L>=5:", h, k, L, "run starts at", w, "rows along the run:",
              ["".join(("h" if struck(h, p) else "") + ("k" if struck(k, p) else "")) for p in range(w, w + L)])
