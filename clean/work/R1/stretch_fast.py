"""R.3 new strikes of row h in its stretch, candidate scan (only positions row h strikes)."""
import sys
from math import isqrt
from three_tooth import sieve
HMAX = int(sys.argv[1])
hn_max = HMAX + 2000
isp = sieve(hn_max * hn_max)
P = [i for i in range(2, hn_max + 1) if isp[i]]
def lpf_ge(x, h):  # no prime factor below h
    for k in P:
        if k >= h or k * k > x: return True
        if x % k == 0: return False
    return True
new = []; bad = []
for i, h in enumerate(P):
    if h < 5 or h > HMAX: continue
    hn = P[i + 1]; lo = -(-(h * h - 1) // 6); hi = (hn * hn - 2) // 6
    u = pow(6, -1, h); cands = set()
    for r in (0, u, h - u):
        start = lo + ((r - lo) % h)
        cands.update(range(start, hi + 1, h))
    for p in sorted(cands):
        if all(lpf_ge(x, h) for x in (p, 6 * p - 1, 6 * p + 1)):
            ok = any(v % h == 0 and isp[v // h] and h < v // h and v < hn * hn for v in (6 * p - 1, 6 * p + 1))
            new.append((h, p, [v // h for v in (6 * p - 1, 6 * p + 1) if v % h == 0], hn))
            if not ok and h >= 7: bad.append((h, p))
print("rows 5..%d: new strikes %d, outside the form (h>=7): %s" % (HMAX, len(new), bad[:10]))
nxt = sum(1 for h, p, ms, hn in new if ms and ms[0] == hn)
print("cofactor m equals the next prime h':", nxt, "of", len(new))
import collections
print("m - h values:", collections.Counter(ms[0] - h for h, p, ms, hn in new if ms).most_common(12))
