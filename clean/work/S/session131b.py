"""Session 131: the blocker of a set of centers. G = {5, 7, 13, 73}.

A gear q (prime >= 5) strikes the center M when q | M - 1 or q | M + 1 and q^2 <= M + 1; the blocker is the least such.
"""
import sys

from sympy import factorint, isprime, nextprime

out = open(sys.argv[1], "w", encoding="utf-8")
G = [5, 7, 13, 73]


def pr(*a):
    print(*a, file=out)


def fac(x):
    f = factorint(x)
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))


def blocker(M):
    best = None
    for m in (M - 1, M + 1):
        if isprime(m):
            continue
        q = min(factorint(m))
        if q * q <= M + 1 and (best is None or q < best):
            best = q
    return best


def tc(x, p):
    return (x * x % p * x - 3 * x) % p


# ---- ray of 401 ----
pr("# P1: ray of w = 401, scales 0..24: gears of G dividing a member (and q^2 <= M + 1), and the blocker")
word = []
for j in range(25):
    M = 6 * 3 ** j * 401
    s = [q for q in G if (M - 1) % q == 0 or (M + 1) % q == 0]
    ok = all(q * q <= M + 1 for q in s)
    word.append(tuple(s))
    pr(f"j={j} j mod 6={j % 6} | G-gears {s} | size ok {ok} | blocker {blocker(M)}")
per = next(p for p in range(1, 25) if all(word[i] == word[i + p] for i in range(25 - p)))
pr(f"# strike-set word period: {per}; scales with no G-gear: {[j for j in range(25) if not word[j]]}")

# ---- towers mod G ----
pr("# P2: towers of n = 1..12, levels 1..30: levels at which q divides T^k(6n) -+ 1")
cnt73 = 0
for n in range(1, 13):
    cells = []
    for q in G:
        x = 6 * n % q
        lv = []
        for k in range(1, 31):
            x = tc(x, q)
            if x in (1, q - 1):
                lv.append(k)
        cells.append(f"{q}: {lv}")
        if q == 73 and lv:
            cnt73 += 1
    pr(f"n={n} | " + " | ".join(cells))
pr(f"# bases with 73 at some level >= 1: {cnt73}")

# ---- the line: M = 6 * 33215 * t ----
pr("# P3: centers M = 6 * 33215 * t, t = 1..12 (members factored completely)")
none = 0
for t in range(1, 13):
    M = 6 * 33215 * t
    b = blocker(M)
    none += b is None
    sG = [q for q in G if (M - 1) % q == 0 or (M + 1) % q == 0]
    pr(f"t={t} M={M} | M-1 = {fac(M - 1)} | M+1 = {fac(M + 1)} | G-gears {sG} | blocker {b if b else 'none'}")
pr(f"# with no blocker: {none} of 12")
pr("# P4: first 5 centers M = 6 * 33215 * t with M - 1 prime")
t, found = 0, 0
while found < 5:
    t += 1
    M = 6 * 33215 * t
    if isprime(M - 1):
        found += 1
        b = blocker(M)
        side = "M+1" if b and (M + 1) % b == 0 else ("M-1" if b else "-")
        pr(f"t={t} M={M} | M-1 prime | M+1 = {fac(M + 1)} | blocker {b if b else 'none'} on {side} | in G {b in G}")
out.close()
