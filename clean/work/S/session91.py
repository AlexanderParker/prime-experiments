"""Session 91 checks: the step-one law, own columns of level rows, root orbits, climbs at columns 2, 23, 87."""
import sys
from sympy import factorint, isprime, nextprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def star(p):
    return p if p % 6 == 1 else -p


def kcol(p):
    return -(star(p) - 1) // 6


def arrows(r):
    return sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)


memo = {}


def ends(r):
    """Lower members of the twin pairs the walk from row r reaches."""
    if r in memo:
        return memo[r]
    if r % 6 == 5 and isprime(r + 2):
        res = frozenset({r})
    elif r % 6 == 1 and isprime(r - 2):
        res = frozenset({r - 2})
    else:
        res = frozenset().union(*[ends(q) for q in arrows(r)])
    memo[r] = res
    return res


def path_up(r, L):
    """Shortest walk from r to a twin member above L, as a list, or None."""
    from collections import deque
    dq = deque([[r]])
    seen = {r}
    while dq:
        w = dq.popleft()
        x = w[-1]
        if (x % 6 == 5 and isprime(x + 2) and x > L) or (x % 6 == 1 and isprime(x - 2) and x - 2 > L):
            return w
        if (x % 6 == 5 and isprime(x + 2)) or (x % 6 == 1 and isprime(x - 2)):
            continue
        for q in arrows(x):
            if q not in seen and L < max(ends(q)):
                seen.add(q)
                dq.append(w + [q])
    return None


twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]

# P1 and P2 (level 1)
exc1 = exc2 = rows = 0
for n in twins:
    X = 6 * n
    L, R = X - 1, X + 1
    m = 36 * n ** 3 - 3 * n
    N, Np = T(X) - 1, T(X) + 1
    assert N == 6 * m - 1
    for p in factorint(N):
        rows += 1
        c = -N // star(p)
        t = (1 - c) // 6
        assert c == 1 - 6 * t and m == kcol(p) + star(p) * t
        aL = (star(p) - 2) % L == 0
        aR = (star(p) - 2) % R == 0
        if aL != ((12 * t + 1) % L == 0) or aR != ((4 * t - 1) % R == 0):
            exc1 += 1
        if aL != ((kcol(p) + n) % L == 0) or aR != ((kcol(p) - n) % R == 0):
            exc1 += 1
        eps = 1 if p % 6 == 1 else -1
        cc = N // p
        if aL != ((2 * cc + 3 * eps) % L == 0) or aR != ((2 * cc - eps) % R == 0):
            exc1 += 1
        if (star(p) - 1) % 18 or kcol(p) % 3:
            exc2 += 1
    for s in factorint(Np):
        rows += 1
        c = Np // star(s)
        t = (1 - c) // 6
        assert c == 1 - 6 * t and -m == kcol(s) + star(s) * t
        aL = (star(s) - 2) % L == 0
        aR = (star(s) - 2) % R == 0
        if aL != ((4 * t - 1) % L == 0) or aR != ((12 * t + 1) % R == 0):
            exc1 += 1
        if aL != ((kcol(s) + n) % L == 0) or aR != ((kcol(s) - n) % R == 0):
            exc1 += 1
        if (star(s) - 1) % 18 or kcol(s) % 3:
            exc2 += 1
say(f"P1 step-one law: twin bases {len(twins)}, rows {rows}, exceptions {exc1}")

# P2 at level 2 (bases to column 60)
exc = 0
cnt = 0
for n in twins:
    if n > 60:
        break
    T2 = T(T(6 * n))
    for v in (T2 - 1, T2 + 1):
        for p in factorint(v):
            cnt += 1
            if (star(p) - 1) % 54 or kcol(p) % 9:
                exc += 1
say(f"P2 own columns: level 1 exceptions {exc2}; level 2 rows {cnt}, exceptions {exc}")

# P3 root orbits and the offset map
exc = 0
nc = 0
p = 5
while p < 20000:
    if p % 9 in (1, 8):
        for sgn, f in ((-1, lambda y, p: (2 - y * y) % p), (1, lambda y, p: (y * y - 2) % p)):
            roots = [y for y in range(p) if (y ** 3 - 3 * y + sgn) % p == 0]
            nc += 1
            if len(roots) != 3:
                exc += 1
                continue
            y0 = roots[0]
            orb = {y0, f(y0, p), f(f(y0, p), p)}
            if orb != set(roots) or f(f(f(y0, p), p), p) != y0:
                exc += 1
            if sgn == -1:
                kp6 = pow(6, -1, p)
                for y in roots:
                    d = (y - 1) * kp6 % p
                    d2 = (-2 * d * (1 + 3 * d)) % p
                    if (6 * d2 + 1) % p != f(y, p):
                        exc += 1
    p = nextprime(p)
say(f"P3 root orbits: cubics {nc}, exceptions {exc}")

# P4 row 19
p = 19
i6 = pow(6, -1, p)
rl = [y for y in range(p) if (y ** 3 - 3 * y - 1) % p == 0]
rr = [y for y in range(p) if (y ** 3 - 3 * y + 1) % p == 0]
say(f"P4 row 19: k_19 = {kcol(19)}; left roots {rl} -> base n = {[y * i6 % p for y in rl]}; "
    f"right roots {rr} -> base n = {[y * i6 % p for y in rr]}; excluded n = +-k_p = {sorted({kcol(19) % p, -kcol(19) % p})}; "
    f"arrows {arrows(19)}")


def level_report(n, levels):
    X = 6 * n
    L = X - 1
    x = X
    for k in range(1, levels + 1):
        x = T(x)
        for side, v in (("N", x - 1), ("N'", x + 1)):
            f = factorint(v)
            for p in sorted(f):
                e = ends(p)
                pth = path_up(p, L)
                say(f"  col {n} level {k} {side} row {p} (p* = 1 mod 2*3^{k+1}: {(star(p) - 1) % (2 * 3 ** (k + 1)) == 0}) "
                    f"k_p = {kcol(p)}, arrows {arrows(p)[:6]}, ends {sorted(e)[:8]}, climb path {pth}")


for n, lv in ((2, 1), (23, 2), (87, 2)):
    say(f"climb at column {n} (L = {6 * n - 1})")
    level_report(n, lv)

# F3 level 1 shortest climb lengths
hist = {}
climb = 0
for n in twins:
    X = 6 * n
    L = X - 1
    best = None
    for v in (T(X) - 1, T(X) + 1):
        for p in factorint(v):
            pth = path_up(p, L)
            if pth is not None and (best is None or len(pth) - 1 < best):
                best = len(pth) - 1
    if best is not None:
        climb += 1
        hist[best] = hist.get(best, 0) + 1
say(f"F3 level 1: bases {len(twins)}, climbing {climb}, shortest walk lengths {dict(sorted(hist.items()))}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session91_out.txt", "w"))
