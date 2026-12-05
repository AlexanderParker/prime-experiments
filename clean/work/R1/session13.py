"""Session 13: the view from the offset. T1: striker classes and H_j. T2: j_min(h)."""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(30000)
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


def run(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r


def row_of(r, x):
    return max(q for q in r[:4] if q * q <= x)


def classes(k, j):
    """Striker classes of h mod k for offset j (rows k >= 5); row 3 as h mod 9; row 2 as 'all'/'none'."""
    if k == 2:
        return "all" if j % 2 == 0 else []
    if k == 3:
        return sorted({c % 9 for c in range(18) if c % 2 and c % 3 and (c * c - 1 + 6 * j) % 18 == 0})
    return sorted(c for c in range(k) if (c * c + 6 * j) % k in (0, 1, 2))


def frame_open(p):
    x = 6 * p + 1
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


if which == "t1":
    JS = (285, 439, 2287, 4443)
    for j in JS:
        print(f"j = {j}: striker classes of h for rows 2..113 (row 3 as h mod 9; [] = island):")
        print("   " + "; ".join(f"{k}: {classes(k, j)}" for k in P if k <= 113))
    CL = {j: {k: set(classes(k, j)) if k >= 3 else classes(k, j) for k in P if k <= 21000} for j in JS}
    H = {j: [] for j in JS}
    bad = Counter()
    inside = Counter()
    for h in [q for q in P if 5 <= q <= 20000]:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        for j in JS:
            if j >= J:
                continue
            inside[j] += 1
            x = h * h + 6 * j
            p = (x - 1) // 6
            rj = row_of(r, x)
            rows = [k for k in P if k <= rj]
            direct = any((p % k == 0) if k in (2, 3) else (x % k in (0, 1, 2)) for k in rows)
            cls = False
            for k in rows:
                if k == 2:
                    hit = CL[j][2] == "all"
                elif k == 3:
                    hit = (h % 9) in CL[j][3]
                else:
                    c = h % k
                    hit = c in CL[j][k] and (c != 0 or h == k)
                if hit:
                    cls = True
                    break
            prim = is_prime(p) and is_prime(x) and is_prime(x - 2)
            bad["direct vs classes"] += direct != cls
            bad["open vs primes"] += (not direct) != prim
            if not direct:
                H[j].append(h)
    print("mismatches:", dict(bad))
    with open("C:/dev/clean/work/R1/s13_Hj.txt", "w") as f:
        for j in JS:
            f.write(f"H_{j} ({len(H[j])} of {inside[j]} primes h <= 20000 with j inside the union): {H[j]}\n")
    for j in JS:
        hs = H[j]
        print(f"H_{j}: {len(hs)} of {inside[j]} h (first inside at h = "
              f"{min(h for h in P if h >= 5 and h <= 20000 and j < (run(h)[4] ** 2 - h * h) // 6)}); "
              f"h mod 5 {dict(Counter(h % 5 for h in hs))}; h mod 9 {dict(sorted(Counter(h % 9 for h in hs).items()))}; "
              f"first 30: {hs[:30]}")

if which == "t2":
    res = []
    for h in [q for q in P if 17 <= q <= 20000]:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        s = (h * h - 1) // 6
        jm = None
        for j in range(J):
            p = s + j
            if not frame_open(p):
                continue
            x = 6 * p + 1
            if is_prime(p) and is_prime(x) and is_prime(x - 2):
                jm = j
                break
        x = h * h + 6 * jm
        st = r.index(row_of(r, x)) + 1
        res.append((jm / J, h, jm, J, st))
    res.sort(reverse=True)
    print("h with no open offset:", [t for t in res if t[2] is None])
    print("ratio distribution: max", res[0][0], "; ratios > 0.3:", sum(1 for t in res if t[0] > 0.3),
          "; stretch of j_min:", dict(Counter(t[4] for t in res)))
    small = 0
    tot = 0
    for ratio, h, jm, J, st in res[:10]:
        r = run(h)
        s = (h * h - 1) // 6
        print(f"\nh = {h}: run {r}; j_min = {jm} (p = {s + jm}, stretch {st}); J = {J}; ratio {ratio:.3f}")
        cnt = 0
        j = 0
        while cnt < 10 and j < J:
            p = s + j
            if frame_open(p):
                x = 6 * p + 1
                rj = row_of(r, x)
                hits = [k for k in P if 11 <= k <= rj and x % k in (0, 1, 2)]
                tot += 1
                if hits and hits[0] <= 23:
                    small += 1
                desc = ", ".join(f"{k} (h = {h % k} mod {k}, classes {classes(k, j)})" for k in hits[:3])
                print(f"   j = {j} (p = {p}): " + (desc if hits else "OPEN"))
                cnt += 1
            j += 1
        print(f"   h mod 11 = {h % 11}, h mod 13 = {h % 13}, h mod 17 = {h % 17}, h mod 19 = {h % 19}, h mod 23 = {h % 23}, h mod 5 = {h % 5}, h mod 9 = {h % 9}")
    print(f"\nsmallest closing row <= 23 in {small} of {tot} early offsets")
    print("top 30 (ratio, h, j_min, J, stretch):", [(round(a, 3), b, c, d, e) for a, b, c, d, e in res[:30]])

if which == "t3":
    allres = []
    small_all = tot_all = 0
    for h in [q for q in P if 17 <= q <= 20000]:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        s = (h * h - 1) // 6
        jm = None
        cnt = 0
        sm = tt = 0
        for j in range(J):
            p = s + j
            if not frame_open(p):
                continue
            x = 6 * p + 1
            if jm is None and is_prime(p) and is_prime(x) and is_prime(x - 2):
                jm = j
            if cnt < 10:
                rj = row_of(r, x)
                hit = next((k for k in P if 11 <= k <= rj and x % k in (0, 1, 2)), None)
                if hit is not None:
                    tt += 1
                    sm += hit <= 23
                cnt += 1
            if jm is not None and cnt >= 10:
                break
        # W30 window: frame-open offsets j < 30, all struck by rows 11..23
        Uempty = None
        if h >= 43:
            Uempty = all(any(x % k in (0, 1, 2) for k in (11, 13, 17, 19, 23))
                         for j in range(30) for p in [s + j] if frame_open(p) for x in [6 * p + 1])
        allres.append((jm / J, h, r[4] - h, Uempty, sm, tt))
        small_all += sm
        tot_all += tt
    allres.sort(reverse=True)
    print(f"baseline: smallest closing row <= 23 in {small_all} of {tot_all} early closed offsets ({small_all / tot_all:.3f})")
    top = [t for t in allres if t[1] >= 43][:30]
    base = [t for t in allres if t[1] >= 43]
    print(f"U empty: top 30 (h >= 43) {sum(t[3] for t in top)} of 30; all h >= 43: {sum(t[3] for t in base)} of {len(base)} "
          f"({sum(t[3] for t in base) / len(base):.3f})")
    # G against median G of h within +-10% of h
    below = 0
    for t in top:
        h = t[1]
        neigh = sorted(u[2] for u in allres if 0.9 * h <= u[1] <= 1.1 * h)
        med = neigh[len(neigh) // 2]
        below += t[2] <= med
    print(f"top 30: G at or below the local median in {below} of 30")
    print("top 30 (ratio, h, G, Uempty):", [(round(a, 3), b, c, d) for a, b, c, d, e, f in top])
    smt = sum(t[4] for t in top)
    ttt = sum(t[5] for t in top)
    print(f"top 30 small-row closure share {smt}/{ttt} = {smt / ttt:.3f}")
