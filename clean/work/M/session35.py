"""Session 35: t1 = reach of a window by turns of its rung; t2 = the walk of one Q and statement S; t3 = successors."""
import math
import sys
from collections import defaultdict

which = sys.argv[1]
NMAX = 170_000
spf = list(range(NMAX + 1))
for i in range(2, math.isqrt(NMAX) + 1):
    if spf[i] == i:
        for j in range(i * i, NMAX + 1, i):
            if spf[j] == j:
                spf[j] = i


def isprime(n):
    return n >= 2 and spf[n] == n


PRIMES = [p for p in range(5, 1000) if isprime(p)]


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
    for p in PRIMES:
        if p > y:
            break
        r *= p
    return r


def twins_local(Q, m, L=None):
    L = Q if L is None else L
    out = []
    for n in range(1, L + 1):
        N = m * Q + n
        if N % 6 == 5 and isprime(N) and isprime(N + 2):
            out.append(n)
    return out


def struck_by(N, lo, hi):
    return any(lo <= p <= hi and N % p == 0 for p in PRIMES if p <= hi)


if which == "t1":
    diff = 0
    first = None
    unreached_total = 0
    for y in [p for p in PRIMES if p <= 61]:
        yp = next_prime(y)
        reach = set()
        for Q in range(3, (yp * yp - 3) // 2 + 2):
            for m in range(1, Q):
                if rung(Q, m) != y:
                    continue
                klo = -(-(m * Q + 2) // 6)
                khi = ((m + 1) * Q + 1) // 6
                reach.update(range(klo, khi + 1))
        for k in range(1, (yp * yp) // 6 + 2):
            if 6 * k - 1 > y and 6 * k + 1 < yp * yp:
                pred = 12 * k >= y * y + 3
                diff += (k in reach) != pred
                if not pred:
                    unreached_total += 1
                    if first is None:
                        first = (y, k, 6 * k - 1, 6 * k + 1)
    print(f"reach: rungs 5..61, differences with 12k >= y^2 + 3: {diff}; smallest unreached (y, k, members) {first}; "
          f"unreached window columns in all {unreached_total}", flush=True)

if which == "t2":
    # (a) the walk
    bad_walk = 0
    nturn = 0
    for Q in range(3, 401):
        rows = {}
        for m in range(1, Q):
            y = rung(Q, m)
            for p in PRIMES:
                if p > y:
                    break
                if p not in rows:
                    rows[p] = (-m * Q) % p  # joins at this m
            alpha = (m * Q) % 6
            O = []
            for n in range(1, Q + 1):
                if (n + alpha) % 6 != 5:
                    continue
                if any(n % p == ph or (n + 2) % p == ph for p, ph in rows.items()):
                    continue
                O.append(n)
            bad_walk += O != twins_local(Q, m)
            nturn += 1
            rows = {p: (ph - Q) % p for p, ph in rows.items()}
    print(f"(a) walk: turns {nturn}, exceptions {bad_walk}", flush=True)
    # (b) statement S
    QM = 150
    turns = [(Q, m, rung(Q, m)) for Q in range(3, QM + 1) for m in range(1, Q) if rung(Q, m) >= 5]
    by = defaultdict(list)
    for Q, m, y in turns:
        by[(y, (m * Q) % (6 * Pof(y)))].append((Q, m))
    pairs = []
    bad_S = 0
    for Q2, m2, y2 in turns:
        for y in [p for p in PRIMES if p < y2]:
            key = (y, (m2 * Q2) % (6 * Pof(y)))
            for Q1, m1 in by.get(key, []):
                L = min(Q1, Q2)
                # absorption: rows (y, y2] striking members of turn (Q2, m2) on [1, L] only where rows <= y strike
                ok = True
                for n in range(1, L + 3):
                    N = m2 * Q2 + n
                    if N % 2 == 0 or N % 3 == 0:
                        continue
                    if struck_by(N, y + 1, y2) and not struck_by(N, 5, y):
                        ok = False
                        break
                if not ok:
                    continue
                A, B = twins_local(Q1, m1, L), twins_local(Q2, m2, L)
                bad_S += A != B
                if Q1 != Q2 and A:
                    pairs.append((max(Q1, Q2), min(Q1, Q2), (Q1, m1, y), (Q2, m2, y2), L, A))
    pairs.sort()
    print(f"(b) S pairs with Q != Q', different rungs, an open column: {len(pairs)}; exceptions {bad_S}", flush=True)
    for pr in pairs[:5]:
        print("   ", pr[2:], flush=True)
    import json
    json.dump([[list(p[2]), list(p[3]), p[4]] for p in pairs], open("C:/dev/clean/work/M/s35_pairs.json", "w"))

if which == "t3":
    import json
    pairs = json.load(open("C:/dev/clean/work/M/s35_pairs.json"))
    first = None
    same = tot = 0
    idx = None
    for i, ((Q1, m1, y1), (Q2, m2, y2), L) in enumerate(pairs):
        if m1 + 1 > Q1 - 1 or m2 + 1 > Q2 - 1:
            continue
        tot += 1
        A = twins_local(Q1, m1 + 1, L)
        B = twins_local(Q2, m2 + 1, L)
        same += A == B
        if A != B and first is None:
            first = ((Q1, m1, y1), (Q2, m2, y2), L, A, B, rung(Q1, m1 + 1), rung(Q2, m2 + 1), (Q1 - Q2) % (6 * 5))
            idx = i
    print(f"successors: pairs {tot}, successors equal {same} ({same / max(1, tot):.3f}); first pair with different "
          f"successors (index {idx}): {first}", flush=True)
