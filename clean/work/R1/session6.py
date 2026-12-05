"""Session 6 tests: uniform coordinate (R.6), offsets no row can reach (R.7), runs of empty
stretches (R.8)."""
import sys
from math import isqrt, prod
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]


def primes_upto(n):
    return [int(x) for x in np.nonzero(sieve(n))[0]]


def struck(k, p):
    return (p * (6 * p - 1) * (6 * p + 1)) % k == 0


def squares(k):
    return {(c * c) % k for c in range(1, k)}


def islands_rule(k):
    """Offsets i mod k that row k never strikes in a stretch of a row h > k (rule I)."""
    sq = squares(k)
    u = pow(6, -1, k)
    out = []
    for i in range(k):
        a = (-6 * i) % k
        if all(((a + j) % k) not in sq for j in range(3)):
            out.append(i)
    return out


def islands_two_tooth(k):
    sq = squares(k)
    return [i for i in range(k) if all(((-6 * i + j) % k) not in sq for j in (0, 2))]


if which == "x":
    bad = 0
    for k in primes_upto(400):
        for p in range(-2000, 2000):
            x = 6 * p + 1
            if k >= 5:
                bad += struck(k, p) != ((x % k) in (0, 1, 2))
            elif k == 2:
                bad += (p % 2 == 0) != (x % 12 == 1)
            else:
                bad += (p % 3 == 0) != (x % 18 == 1)
    print("X: rows 2..400, p in [-2000, 2000), mismatches:", bad)

elif which == "islands":
    P = primes_upto(10 ** 5)
    rows = [k for k in primes_upto(47) if k >= 5]
    bad = 0
    sub_bad = 0
    for k in rows:
        rule = islands_rule(k)
        # direct sweep: every residue h^2 mod k met by primes 5 <= h < 1e5, h != k
        met = {(h * h) % k for h in P if h > k}
        reach = {i for i in range(k) if any(((r + 6 * i) % k) in (0, 1, 2) for r in met)}
        direct = sorted(set(range(k)) - reach)
        bad += direct != rule
        two = islands_two_tooth(k)
        sub_bad += not set(rule) <= set(two)
        a_list = [(-6 * i) % k for i in rule]
        print(f"row {k:2d}: islands {rule} (count {len(rule)}, k/8 = {k/8:.2f}); a = -6i: {sorted(a_list)};"
              f" two-tooth islands {two}")
    print("rule vs direct sweep mismatches:", bad, "; three-tooth not inside two-tooth:", sub_bad)
    for B in (7, 11, 13):
        R = [k for k in rows if 7 <= k <= B]
        M = prod(R)
        cls = [i for i in range(M) if all((i % k) in islands_rule(k) for k in R)]
        print(f"B = {B}: rows {R}, modulus {M}, classes {cls}")

elif which == "free":
    HMAX = 5000
    P = primes_upto(HMAX + 200)
    Pset = set(P)
    NP = (P[-1] ** 2) // 6 + 10
    isp = sieve(6 * NP + 10)
    isl = {k: set(islands_rule(k)) for k in P if 5 <= k <= 13}
    res = {}
    for B in (7, 11, 13):
        R = [k for k in (7, 11, 13) if k <= B]
        hist = []
        for idx, h in enumerate(P):
            if h < 17 or h > HMAX:
                continue
            h2 = P[idx + 1]
            s, s2 = (h * h - 1) // 6, (h2 * h2 - 1) // 6
            E = sum(1 for p in range(s, s2) if isp[p] and isp[6 * p - 1] and isp[6 * p + 1])
            big = [k for k in P if B < k <= h]
            free = 0
            for i in range(s2 - s):
                if not all((i % k) in isl[k] for k in R):
                    continue
                p = s + i
                if p % 2 == 0 or p % 3 == 0 or struck(5, p):
                    continue
                if any(struck(k, p) for k in big):
                    continue
                free += 1
                assert isp[p] and isp[6 * p - 1] and isp[6 * p + 1], (h, p)
            hist.append((h, E, free))
        res[B] = hist
        empt_with = sum(1 for h, E, f in hist if E == 0 and f > 0)
        none = [h for h, E, f in hist if f == 0]
        print(f"B = {B}: stretches 17..{HMAX}: {len(hist)}; empty with a free island {empt_with};"
              f" without a free island {len(none)}; last without {none[-1] if none else None}")
        for lo, hi in ((17, 100), (100, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5001)):
            seg = [f for h, E, f in hist if lo <= h < hi]
            share = sum(1 for f in seg if f > 0) / len(seg)
            print(f"   rows [{lo},{hi}): {len(seg)} stretches, share with a free island {share:.3f},"
                  f" mean free islands {np.mean(seg):.2f}")
        print("   rows without a free island above 1000:", [h for h in none if h > 1000][:40])

elif which == "census":
    HMAX = 30000
    P = primes_upto(HMAX + 200)
    idx_of = {h: i for i, h in enumerate(P)}
    s = lambda h: (h * h - 1) // 6  # noqa: E731
    PMAX = s(P[idx_of[max(h for h in P if h <= HMAX)] + 1])
    # three-tooth machine on positions [0, PMAX), each row acting from its square on
    open_ = np.ones(PMAX + 1, dtype=bool)
    open_[:5] = False
    open_[0::2] = False
    open_[0::3] = False
    for k in P:
        if k < 5 or k > HMAX:
            continue
        start = s(k)
        c = pow(6, -1, k)
        for r in {0, c % k, (-c) % k}:
            first = start + ((r - start) % k)
            open_[first::k] = False
    # gate against direct primality at small p
    isp = sieve(6 * 200000 + 10)
    for p in range(31, 200000):
        assert open_[p] == bool(isp[p] and isp[6 * p - 1] and isp[6 * p + 1]), p
    opens = np.flatnonzero(open_)
    del open_
    print("open gear columns below", PMAX, ":", len(opens))
    E = {}
    for i, h in enumerate(P):
        if 5 <= h <= HMAX:
            E[h] = int(np.searchsorted(opens, s(P[i + 1])) - np.searchsorted(opens, s(h)))
    empty = [h for h in E if E[h] == 0]
    print("empty stretches to row", HMAX, ":", len(empty))
    print(empty)
    # runs of consecutive empty stretches
    runs, cur = [], []
    for h in E:
        if E[h] == 0:
            cur.append(h)
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    print("run lengths:", Counter(len(r) for r in runs), "; runs of length >= 2:", [r for r in runs if len(r) >= 2])
    gaps = Counter(P[idx_of[h] + 1] - h for h in empty)
    print("gap to next prime among empty stretches:", sorted(gaps.items()))
    print("empty with gap 2:", [h for h in empty if P[idx_of[h] + 1] - h == 2])
    print("E(h) at rows 5000..30000, minimum and its row:", min((E[h], h) for h in E if h > 5000))
    print("minimum E(h) by band:", [(lo, min(E[h] for h in E if lo <= h < 2 * lo)) for lo in (500, 1000, 2000, 4000, 8000, 16000)])
    with open("C:/dev/clean/work/R1/s6_census.txt", "w") as f:
        for h in E:
            f.write(f"{h} {E[h]}\n")
    # F(q): full stretches inside the window, for q at stretch boundaries
    def F(q):
        n = 0
        for i, h in enumerate(P[:-1]):
            if h < 5:
                continue
            h2 = P[i + 1]
            if q + 2 < h * h and h2 * h2 <= 6 * q + 7:
                n += 1
            if h * h > 6 * q + 7:
                break
        return n
    for q in (185, 191, 500, 1009, 7553, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8):
        print(f"F({q}) = {F(q)}")
    lowF = [q for q in range(185, 20000) if F(q) < 4]
    print("q in [185, 20000) with F(q) < 4:", len(lowF), "largest", max(lowF) if lowF else None)
    lowF1 = [q for q in range(185, 20000) if F(q) < 1]
    print("q in [185, 20000) with F(q) = 0:", lowF1[:20], len(lowF1))

elif which == "gap2":
    E = {}
    with open("C:/dev/clean/work/R1/s6_census.txt") as f:
        for line in f:
            h, e = map(int, line.split())
            E[h] = e
    P = sorted(E)
    Pall = primes_upto(30200)
    nxt = {Pall[i]: Pall[i + 1] for i in range(len(Pall) - 1)}
    for HM in (5000, 30000):
        emp2 = [h for h in P if h <= HM and E[h] == 0 and nxt[h] - h == 2]
        all2 = [h for h in P if 17 <= h <= HM and nxt[h] - h == 2]
        print(f"to row {HM}: empty gap-2 stretches {len(emp2)}: {emp2}")
        for k in (7, 11, 13, 5):
            ce = Counter((h * h) % k for h in emp2)
            ca = Counter((h * h) % k for h in all2)
            cm = Counter(h % k for h in emp2)
            print(f"  mod {k}: h^2 among empty {dict(sorted(ce.items()))}; among all {len(all2)} gap-2 rows"
                  f" {dict(sorted(ca.items()))}; h mod {k} among empty {dict(sorted(cm.items()))}")
        print("  h mod 30 among empty:", dict(sorted(Counter(h % 30 for h in emp2).items())),
              " among all:", dict(sorted(Counter(h % 30 for h in all2).items())))
        print("  (h^2 mod 7, 11, 13) among empty:", sorted(Counter(((h*h) % 7, (h*h) % 11, (h*h) % 13) for h in emp2).items()))

if which == "ext":
    # F(q) >= 4 for every q >= 185 up to the census: for consecutive primes p_j < ... < p_{j+5},
    # the worst q for which p_{j+1} is the first row with q + 2 < h^2 is q = p_j^2 - 2; F(q) >= 4
    # there needs p_{j+5}^2 <= 6 q + 7 = 6 p_j^2 - 5.
    P = primes_upto(40000)
    bad = [(P[j], P[j + 5]) for j in range(len(P) - 5) if P[j] >= 13 and P[j + 5] ** 2 > 6 * P[j] ** 2 - 5]
    print("primes 13 <= p_j < 40000 with p_{j+5}^2 > 6 p_j^2 - 5:", bad)
    worst = max(P[j + 5] / P[j] for j in range(len(P) - 5) if P[j] >= 13)
    print("largest p_{j+5}/p_j for p_j >= 13:", worst, "(sqrt 6 = 2.4495)")
    # q in [185, 13^2 - 2]: direct
    def F(q):
        n = 0
        for i in range(len(P) - 1):
            h, h2 = P[i], P[i + 1]
            if h >= 5 and q + 2 < h * h and h2 * h2 <= 6 * q + 7:
                n += 1
            if h * h > 6 * q + 7:
                break
        return n
    print("min F(q) for q in [185, 400]:", min(F(q) for q in range(185, 401)))
    # GC_q from the census: rebuild the opens and check consecutive opens a < b with b >= 6a
    HMAX = 30000
    s = lambda h: (h * h - 1) // 6  # noqa: E731
    PMAX = s(30011)
    open_ = np.ones(PMAX + 1, dtype=bool)
    open_[:5] = False
    open_[0::2] = False
    open_[0::3] = False
    for k in P:
        if k < 5 or k > HMAX:
            continue
        start = s(k)
        c = pow(6, -1, k)
        for r in {0, c % k, (-c) % k}:
            open_[start + ((r - start) % k)::k] = False
    opens = np.flatnonzero(open_)
    del open_
    a, b = opens[:-1].astype(np.int64), opens[1:].astype(np.int64)
    rat = b / a
    j = int(np.argmax(rat[a >= 31]) + np.searchsorted(a, 31))
    print("consecutive open gear columns a < b (a >= 31) with b >= 6a:", int(np.sum((b >= 6 * a) & (a >= 31))),
          "; largest b/a:", float(rat[j]), "at", int(a[j]), int(b[j]))
    print("GC_q holds for every q in [185, %d] (window ((q+1)/6, q] inside the census)" % PMAX)
