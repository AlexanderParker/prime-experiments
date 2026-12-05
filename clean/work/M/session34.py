"""Session 34: line M, the self-similar map. t1 = exactness of the map; t2 = C7-2 and TR carried; t3 = not carried."""
import math
import sys
from collections import defaultdict

which = sys.argv[1]
QMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 400
NMAX = (QMAX + 1) * QMAX + 10

spf = list(range(NMAX + 1))
for i in range(2, math.isqrt(NMAX) + 1):
    if spf[i] == i:
        for j in range(i * i, NMAX + 1, i):
            if spf[j] == j:
                spf[j] = i


def isprime(n):
    return n >= 2 and spf[n] == n


def pf(n):
    s = set()
    while n > 1:
        p = spf[n]
        s.add(p)
        while n % p == 0:
            n //= p
    return s


def prev_prime(x):
    while x >= 2 and not isprime(x):
        x -= 1
    return x


def next_prime(x):
    x += 1
    while not isprime(x):
        x += 1
    return x


def turn(Q, m):
    klo = -(-(m * Q + 2) // 6)
    khi = ((m + 1) * Q + 1) // 6
    y = prev_prime(math.isqrt((m + 1) * Q + 2))
    return klo, khi, y


def struck(k, lo, hi):
    """rows p in [lo, hi] (primes >= 5) striking column k"""
    out = set()
    for n in (6 * k - 1, 6 * k + 1):
        for p in pf(n):
            if p >= 5 and lo <= p <= hi:
                out.add(p)
    return out


def window_open(y):
    """does the window (y, y'^2) of {5..y} hold an opening (a twin with both members in it)"""
    yp = next_prime(y)
    for k in range((y + 1) // 6 + 1, (yp * yp - 1) // 6 + 1):
        if 6 * k - 1 > y and 6 * k + 1 < yp * yp:
            if not struck(k, 5, y):
                return True
    return False


if which == "t1":
    bad = defaultdict(int)
    ncol = ndrop = nturn = 0
    for Q in range(3, QMAX + 1):
        for m in range(1, Q):
            klo, khi, y = turn(Q, m)
            nturn += 1
            yp = next_prime(y)
            if klo <= khi:
                bad["M3"] += not (6 * klo - 1 > y and 6 * khi + 1 < yp * yp)
                W = (yp * yp - 1) // 6
                bad["M3 share"] += (khi - klo + 1) * (m + 1) > W + 1
            for k in range(klo, khi + 1):
                ncol += 1
                A = struck(k, 5, Q)
                B = struck(k, 5, y)
                bad["M1"] += bool(A) != bool(B)
                for p in A:
                    if p > y:
                        ndrop += 1
                        n = 6 * k - 1 if (6 * k - 1) % p == 0 else 6 * k + 1
                        bad["M2"] += not (5 <= spf[n] <= y)
                bad["M4"] += (not A) != (isprime(6 * k - 1) and isprime(6 * k + 1))
    print(f"Q in [3, {QMAX}]: turns {nturn}, columns {ncol}, dropped-row strikes {ndrop}; exceptions {dict(bad)}",
          flush=True)

if which == "share":
    mx, ex, bad_num, nover = 0, None, 0, 0
    for Q in range(3, QMAX + 1):
        for m in range(1, Q):
            klo, khi, y = turn(Q, m)
            yp = next_prime(y)
            W = (yp * yp - 1) // 6
            c = khi - klo + 1
            e = (m + 1) * c - W
            nover += e > 1
            if e > mx:
                mx, ex = e, (Q, m, y, c, W)
            bad_num += not ((m + 1) * Q < yp * yp)
    print(f"columns: turns with (m+1) c_m > W + 1: {nover}, max excess {mx} at (Q, m, y, c_m, W) = {ex}; numbers: "
          f"(m+1) Q < y'^2 exceptions {bad_num}", flush=True)

if which == "t2":
    bad = defaultdict(int)
    elig = two = one_ex = one_sq = 0
    tr_rows = tr_drop = tr_mult2 = 0
    for Q in range(3, QMAX + 1):
        for m in range(1, Q):
            klo, khi, y = turn(Q, m)
            if y < 5:
                continue
            h = y
            hp = next_prime(h)
            # A-C7
            for k in range(klo, khi + 1):
                if 6 * k + 1 < h * h:
                    continue
                n1, n2 = 6 * k - 1, 6 * k + 1
                if spf[n1] < h or spf[n2] < h:
                    continue
                elig += 1
                S = struck(k, h, Q)
                form = None
                for n, o in ((n1, n2), (n2, n1)):
                    if n % h == 0 and isprime(n // h) and n // h >= h and n < hp * hp:
                        form = (n // h, o)
                if bool(S) != (form is not None):
                    bad["A-C7 iff"] += 1
                    continue
                if form:
                    mp, other = form
                    expect = {p for p in (h, mp) if 5 <= p <= Q}
                    bad["A-C7 rows"] += S != expect
                    bad["A-C7 partner"] += not isprime(other)
                    if mp == h:
                        one_sq += 1
                    elif mp <= Q:
                        two += 1
                    else:
                        one_ex += 1
            # A-TR
            cnt = defaultdict(int)
            hits = defaultdict(list)
            for k in range(klo, khi + 1):
                for n in (6 * k - 1, 6 * k + 1):
                    for p in pf(n):
                        if p >= 5:
                            cnt[p] += 1
                            hits[p].append(n)
            for p in list(cnt):
                if 2 * p > Q - 1 and p <= Q:
                    tr_rows += 1
                    bad["A-TR"] += cnt[p] > 1
                    if p > y:
                        tr_drop += 1
                        lp = spf[hits[p][0]]
                        tr_mult2 += cnt[lp] >= 2
    print(f"A-C7: eligible columns {elig}, struck with m' <= Q (two rows) {two}, m' > Q (one row) {one_ex}, "
          f"m' = h {one_sq}; A-TR: rows p > (Q-1)/2 striking a turn {tr_rows}, of them above y {tr_drop}, whose kept "
          f"row strikes the slice >= 2 times {tr_mult2}; exceptions {dict(bad)}", flush=True)

if which == "t3":
    first_n1 = first_n2 = None
    n1_count = 0
    n_turns = 0
    wcache = {}
    for Q in range(3, QMAX + 1):
        for m in range(1, Q):
            klo, khi, y = turn(Q, m)
            if y < 5:
                continue
            n_turns += 1
            empty = all(struck(k, 5, Q) for k in range(klo, khi + 1))
            if y not in wcache:
                wcache[y] = window_open(y)
            if empty and wcache[y]:
                n1_count += 1
                if first_n1 is None:
                    first_n1 = (Q, m, y, klo, khi)
            if first_n2 is None:
                for k in range(klo, khi + 1):
                    A = struck(k, 5, Q)
                    if any(p > y for p in A):
                        first_n2 = (Q, m, y, k, sorted(A), sorted(struck(k, 5, y)))
                        break
    print(f"N1: first (Q, m, y, klo, khi) = {first_n1}; turns with y >= 5: {n_turns}, window open and turn empty: "
          f"{n1_count}", flush=True)
    print(f"N2: first (Q, m, y, column, rows side A, rows side B) = {first_n2}", flush=True)
