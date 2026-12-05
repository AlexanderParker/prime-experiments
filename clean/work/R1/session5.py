"""Session 5 tests: generator (R.2.4), stretches (R.4), carry-over (R.5)."""
import sys
from math import isqrt
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve, teeth  # noqa: E402

which = sys.argv[1]


def struck(h, p):
    return (p * (6 * p - 1) * (6 * p + 1)) % h == 0


def primes_upto(n):
    return [int(x) for x in np.nonzero(sieve(n))[0]]


if which == "gen":
    P = [h for h in primes_upto(500) if h >= 5]
    bad = 0
    for h in P:
        T = teeth(h)
        for d in range(1, 601):
            lhs = any((x % h) in T and ((x + d) % h) in T for x in range(h))
            v = (6 * d - 2) * (6 * d - 1) * (6 * d) * (6 * d + 1) * (6 * d + 2)
            bad += lhs != (v % h == 0)
    print("generator: rows 5..500, d 1..600, mismatches:", bad)
    for d in range(1, 6):
        print("  d=%d rows:" % d, [h for h in P if ((6*d-2)*(6*d-1)*(6*d)*(6*d+1)*(6*d+2)) % h == 0])
    for q in (191, 1009, 7553):
        lo = (q + 1) // 6 + 1
        L = q - lo + 1
        H = isqrt(6 * q + 1)
        rows = [h for h in primes_upto(H)]
        print(f"  q={q}: window [{lo},{q}] L={L}, rows up to {rows[-1]} ({len(rows)} rows), 6L+2={6*L+2},"
              f" sparse threshold for a run of this length {6*L+2}; largest row / threshold = {rows[-1]/(6*L+2):.4f};"
              f" strikes of the top row in the window {sum(struck(rows[-1], p) for p in range(lo, q + 1))}")

elif which == "stretch":
    HMAX = 5000
    N = 6 * ((HMAX + 100) ** 2) // 6 + 10
    isp = sieve(N + 10)
    P = primes_upto(HMAX + 100)
    s = {h: (h * h - 1) // 6 for h in P if h >= 5}
    E = {}
    for i, h in enumerate(P):
        if h < 5 or h > HMAX:
            continue
        a, b = s[h], s[P[i + 1]]
        E[h] = sum(1 for p in range(a, b) if isp[p] and isp[6 * p - 1] and isp[6 * p + 1])
    empty = [h for h in E if E[h] == 0]
    print("rows h <= %d with E(h) = 0:" % HMAX, empty)
    print("E(h) for h = 5..113:", [(h, E[h]) for h in E if h <= 113])
    # length law
    badl = 0
    for i, h in enumerate(P):
        if 5 <= h <= HMAX:
            g = P[i + 1] - h
            l = s[P[i + 1]] - s[h]
            badl += (6 * l != g * (2 * h + g)) or (l % 4 != 0)
    print("length law mismatches, rows 5..%d:" % HMAX, badl)
    # W: GC_q via stretches vs direct, q in [185, 1e5]
    gcp = np.zeros(10 ** 5 + 1, dtype=bool)
    for p in range(2, 10 ** 5 + 1):
        gcp[p] = isp[p] and isp[6 * p - 1] and isp[6 * p + 1]
    pref = np.cumsum(gcp)
    rowof = {}
    starts = sorted((s[h], h) for h in s)
    import bisect
    st = [x[0] for x in starts]
    badw = 0
    for q in range(185, 10 ** 5 + 1):
        lo = (q + 1) // 6 + 1
        direct = pref[q] - pref[lo - 1] > 0
        ia = bisect.bisect_right(st, lo) - 1
        ib = bisect.bisect_right(st, q) - 1
        a, b = starts[ia][1], starts[ib][1]
        if a == b:
            tot = pref[q] - pref[lo - 1]
        else:
            tot = pref[starts[ia + 1][0] - 1] - pref[lo - 1]
            tot += sum(E[starts[j][1]] for j in range(ia + 1, ib))
            tot += pref[q] - pref[starts[ib][0] - 1]
        badw += direct != (tot > 0)
    print("W: q in [185, 1e5], mismatches:", badw)
    q = 1009
    lo = (q + 1) // 6 + 1
    ia = bisect.bisect_right(st, lo) - 1
    ib = bisect.bisect_right(st, q) - 1
    print(f"  q=1009: window [{lo},{q}]; rows a={starts[ia][1]} (end piece [{lo},{starts[ia+1][0]-1}]),"
          f" full stretches of rows {[starts[j][1] for j in range(ia+1, ib)]}, row b={starts[ib][1]} (end piece [{starts[ib][0]},{q}])")
    # worked empty stretches
    for hs in ([17], [29, 31, 37]):
        for h in hs:
            i = P.index(h)
            a, b = s[h], s[P[i + 1]]
            rows = [k for k in P if k <= h]
            first = []
            for p in range(a, b):
                ks = [k for k in rows if struck(k, p)]
                first.append((p, ks[0] if ks else None, ks))
            print(f"h={h}: stretch [{a},{b-1}] length {b-a}, E={E[h]}, h^2 mod k for k<h:",
                  {k: (h * h) % k for k in rows if 5 <= k < h})
            print("   first strikers:", " ".join(f"{p}:{f}" for p, f, _ in first))
            print("   counts:", sorted(Counter(f for _, f, _ in first).items(), key=lambda x: x[0] or 0))
            print("   positions struck only by row 2 or only by one row:",
                  [(p, ks) for p, f, ks in first if len(ks) == 1])

elif which == "lock":
    for rows_mode in ("with23", "only5up"):
        for Q in (7, 11, 13, 17, 19):
            R = [h for h in primes_upto(Q) if (h >= 5 or rows_mode == "with23")]
            per = 1
            for h in R:
                per *= h
            x = np.arange(per)
            st = np.zeros(per, dtype=bool)
            for h in R:
                for r in teeth(h):
                    st |= (x % h) == r
            opn = np.nonzero(~st)[0]
            # maximal runs between consecutive openings (cyclic)
            viol, Ls, n = 0, Counter(), 0
            m5 = {}
            for i in range(len(opn)):
                a = opn[i]
                b = opn[(i + 1) % len(opn)] + (per if i + 1 == len(opn) else 0)
                L = b - a - 1
                if L <= 0:
                    continue
                n += 1
                s0 = a + 1
                c5 = sum(1 for j in range(s0, s0 + L) if j % 5 in (4, 0, 1))
                if L not in m5:
                    m5[L] = max(sum(1 for j in range(r, r + L) if j % 5 in (4, 0, 1)) for r in range(5))
                viol += c5 != m5[L]
                Ls[L % 5] += 1
            res_ok = all(L - m5[L] == 2 * (L // 5) + (1 if L % 5 == 4 else 0) for L in m5)
            print(f"lock {rows_mode} Q={Q}: maximal runs {n}, lock violations {viol}, L mod 5 counts {dict(Ls)},"
                  f" residual formula holds {res_ok}, opening residues mod 5 {sorted(set(int(o) % 5 for o in opn))}")

elif which == "holder":
    viol = 0
    tested = 0
    for Q in (11, 13, 17):
        R = [h for h in primes_upto(Q)]
        per = 1
        for h in R:
            per *= h
        x = np.arange(per)
        st = np.zeros(per, dtype=bool)
        for h in R:
            for r in teeth(h):
                st |= (x % h) == r
        opn = np.nonzero(~st)[0]
        for i in range(len(opn) - 1):
            a, b = opn[i] + 1, opn[i + 1]
            if b - a < 2:
                continue
            prev = None
            for Q2 in [p for p in primes_upto(29) if p >= Q]:
                R2 = primes_upto(Q2)
                hold = set()
                for p in range(a, b):
                    ks = [k for k in R2 if (p % k) in teeth(k)]
                    if len(ks) == 1:
                        hold.add(ks[0])
                if prev is not None and not hold <= prev:
                    viol += 1
                prev = hold
            tested += 1
    print("holder law: runs followed", tested, "violations", viol)
