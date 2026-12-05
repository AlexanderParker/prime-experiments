"""Session 36: t1 = turn-as-segment law and the dictionary with the primorial flip; t2 = joining rows built."""
import math
import sys
from collections import defaultdict

which = sys.argv[1]
NMAX = 6_000_000
sieve = bytearray([1]) * (NMAX + 1)
sieve[0] = sieve[1] = 0
for i in range(2, math.isqrt(NMAX) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(range(i * i, NMAX + 1, i)))
PR = [p for p in range(5, 20000) if sieve[p]]


def isprime(n):
    if n <= NMAX:
        return n >= 2 and sieve[n] == 1
    if n % 2 == 0:
        return False
    r = math.isqrt(n)
    f = 3
    while f <= r:
        if n % f == 0:
            return False
        f += 2
    return True


def lpf(n):
    for p in [2, 3] + PR:
        if n % p == 0:
            return p
        if p * p > n:
            return n
    f = PR[-1] + 2
    while f * f <= n:
        if n % f == 0:
            return f
        f += 2
    return n


def prev_prime(x):
    while x >= 2 and not isprime(x):
        x -= 1
    return x


def next_prime(x):
    x += 1
    while not isprime(x):
        x += 1
    return x


def rung(Q, m):
    return prev_prime(math.isqrt((m + 1) * Q + 2))


def Pof(y):
    r = 1
    for p in PR:
        if p > y:
            break
        r *= p
    return r


def twins_local(base, L):
    return [n for n in range(1, L + 1) if (base + n) % 6 == 5 and isprime(base + n) and isprime(base + n + 2)]


def seg_direct(o, L, y):
    rows = [p for p in PR if p <= y]
    return [n for n in range(1, L + 1) if (o + n) % 6 == 5 and
            all((o + n) % p and (o + n + 2) % p for p in rows)]


if which == "t1":
    tables = {}
    for y in (5, 7, 11, 13):
        M = 6 * Pof(y)
        rows = [p for p in PR if p <= y]
        tables[y] = bytearray(1 if (r % 6 == 5 and all(r % p and (r + 2) % p for p in rows)) else 0 for r in range(M))
    bad_tab = bad_dir = ntab = ndir = 0
    for Q in range(3, 151):
        for m in range(1, Q):
            y = rung(Q, m)
            if y < 5:
                continue
            tw = twins_local(m * Q, Q)
            if y <= 13:
                M = 6 * Pof(y)
                o = (m * Q) % M
                seg = [n for n in range(1, Q + 1) if tables[y][(o + n) % M]]
                bad_tab += seg != tw
                ntab += 1
            else:
                bad_dir += seg_direct(m * Q, Q, y) != tw
                ndir += 1
    print(f"TS: turns by table {ntab}, differences {bad_tab}; by direct divisibility {ndir}, differences {bad_dir}",
          flush=True)
    for s in (7, 11):
        P = Pof(s)
        pats = []
        bad_r = 0
        for t in range(1, 6):
            o = (6 * P * t) ** 2 - 3 * P
            pat = seg_direct(o, 6 * P - 2, s)
            pats.append(pat)
            ystar = prev_prime(math.isqrt((6 * P * t) ** 2 + 3 * P))
            surv = [n for n in pat if all((o + n) % p and (o + n + 2) % p for p in PR if s < p <= ystar)]
            tw = [n for n in twins_local(o, 6 * P - 2)]
            bad_r += surv != tw
        same = all(pt == pats[0] for pt in pats)
        print(f"D at s = {s}: home pattern the same at t = 1..5: {same} ({len(pats[0])} open columns); twins = openings "
              f"free of rows (s, y*]: differences {bad_r}", flush=True)

if which == "t2":
    bad = defaultdict(int)
    ncar = nstr = nopen = 0
    above = 0
    first = {}
    for y in (5, 7, 11):
        M6 = 6 * Pof(y)
        for Q in range(5, 151):
            Qp = Q + M6
            for m in range(1, Q):
                if rung(Q, m) != y:
                    continue
                ry = rung(Qp, m)
                joining = [p for p in PR if y < p <= ry]
                for n in twins_local(m * Q, Q):
                    nopen += 1
                    N = m * Qp + n
                    # build: first joining row by walk phase
                    pb = None
                    for p in joining:
                        ph = (-m * Qp) % p
                        if n % p == ph or (n + 2) % p == ph:
                            pb = p
                            break
                    # direct
                    car = isprime(N) and isprime(N + 2)
                    bad["{5..y} part not carried"] += (N % 6 != 5) or any(N % p == 0 or (N + 2) % p == 0
                                                                          for p in PR if p <= y)
                    if car:
                        ncar += 1
                        bad["carried but built struck"] += pb is not None
                        continue
                    nstr += 1
                    pd = min(lpf(N), lpf(N + 2))
                    bad["first row"] += pb != pd
                    mem = N if N % pd == 0 else N + 2
                    pnext = next_prime(pd)
                    if mem < pnext * pnext:
                        mp = mem // pd
                        bad["C7-2 form"] += not (isprime(mp) and mp >= pd)
                    else:
                        above += 1
                    key = (Q, y)
                    if key not in first or m < first[key][0]:
                        first[key] = (m, n, N, pd, mem // pd)
    order = sorted(first.items())
    print(f"openings of Q in the y-regimes {nopen}: carried {ncar}, struck {nstr}; first strikes at members >= p'^2 "
          f"{above}; exceptions {dict(bad)}", flush=True)
    print(f"(Q, y) with a struck carried opening: {len(order)}; smallest instance (Q, y) -> (m, n, member N, row p, "
          f"cofactor): {order[0] if order else None}", flush=True)
    print("   next:", order[1:4], flush=True)
