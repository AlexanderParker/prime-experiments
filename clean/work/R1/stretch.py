"""R.3 the stretch law, R.3.1 the map between scales.

Stretch of row h: positions p with h^2 <= 6p + 1 < h'^2 (h' the next prime).
New strike of row h: p in the stretch, struck by row h, struck by no prime row below h.
"""
import sys
from math import isqrt

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

HMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 4
N = (HMAX + 200) ** 2
isp = sieve(N)
primes = [i for i in range(2, isqrt(N) + 2) if isp[i]]


def struck(h, p):
    return (p * (6 * p - 1) * (6 * p + 1)) % h == 0


def next_prime(h):
    x = h + 1
    while not isp[x]:
        x += 1
    return x


new = []
map_bad = 0
for h in primes:
    if h < 5 or h > HMAX:
        continue
    hn = next_prime(h)
    lo = -(-(h * h - 1) // 6)  # least p with 6p + 1 >= h^2
    hi = (hn * hn - 2) // 6  # largest p with 6p + 1 < h'^2
    below = [k for k in primes if k < h]
    for p in range(lo, hi + 1):
        sh = struck(h, p)
        open_below = not any(struck(k, p) for k in below)
        if sh and open_below:
            form = None
            for v in (6 * p - 1, 6 * p + 1):
                if v % h == 0:
                    m = v // h
                    if isp[m] and h < m and h * m < hn * hn:
                        form = (v, m)
            new.append((h, p, form))
        # map check for h >= 7: open gear column <=> open below and not in N_h
        if h >= 7:
            gc_open = bool(isp[p] and isp[6 * p - 1] and isp[6 * p + 1])
            in_N = any(v % h == 0 and isp[v // h] and h < v // h and v < hn * hn for v in (6 * p - 1, 6 * p + 1))
            if gc_open != (open_below and not in_N):
                map_bad += 1

r113 = [x for x in new if x[0] <= 113]
print("new strikes, rows 5..113:", len(r113), r113)
print("new strikes, rows 5..%d:" % HMAX, len(new))
print("  rows with a new strike:", sorted({x[0] for x in new})[:60])
print("  outside the form (h >= 7):", [x for x in new if x[0] >= 7 and x[2] is None])
print("map mismatches, rows 7..%d, every stretch position:" % HMAX, map_bad)
for x in new[:40]:
    h, p, form = x
    print("   h=%d p=%d members %d, %d, p itself %d; form %s" % (h, p, 6 * p - 1, 6 * p + 1, p, form))
