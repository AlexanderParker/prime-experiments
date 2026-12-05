"""Session 90 checks: upward maps on turn pairs. Every check compares two sets or two maps; examples printed."""
from math import gcd

N = 3_000_000
spf = list(range(N + 1))
for i in range(2, int(N ** 0.5) + 1):
    if spf[i] == i:
        for k in range(i * i, N + 1, i):
            if spf[k] == k:
                spf[k] = i


def factor(n):
    n = abs(n)
    f = []
    if n <= N:
        while n > 1:
            p = spf[n]
            f.append(p)
            n //= p
        return f
    d = 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


def isprime(n):
    n = abs(n)
    return n >= 2 and factor(n) == [n]


def k_of(u):
    assert (1 - u) % 6 == 0
    return (1 - u) // 6


def star(p):
    return p if p % 6 == 1 else -p


def T(x):
    return x ** 3 - 3 * x


ROWS = [p for p in range(5, 2000) if isprime(p)]
MULTS = [u for u in range(-599, 600) if u % 6 == 1]
out = []


def report(name, exc, extra=""):
    out.append(f"{name}: exceptions {exc}{(' ; ' + extra) if extra else ''}")


# C1
exc = 0
cells = 0
for s in MULTS[::3]:
    ks = k_of(s)
    for u in MULTS:
        ku = k_of(u)
        cells += 1
        if 2 - s * u != s * (2 - u) + 12 * ks or k_of(s * u) != ks + s * ku:
            exc += 1
        # column form: new partner column -k_(su) = carry of old partner column (-k_u) by s, shifted by -2 k_s
        if -k_of(s * u) != (ks + s * (-ku)) - 2 * ks:
            exc += 1
        for r in ROWS[:12]:
            bl = (2 - s * u) % r == 0
            if s % r == 0:
                if bl:
                    exc += 1
            elif bl != ((u - 2 * pow(s, -1, r)) % r == 0):
                exc += 1
            if (2 - u) % r == 0 and s % r != 0:
                if bl != (ks % r == 0):
                    exc += 1
report("C1 carry on a turn pair", exc, f"cells {cells}")

# C2
exc = 0
for u in MULTS[::20]:
    for v0 in range(-40, 41):
        for M in (6, 30, 42, 66, 210):
            for r in ROWS[:10]:
                never = all((2 - u * (v0 + M * m)) % r for m in range(r))
                pred = (u % r == 0) or (M % r == 0 and (2 - u * v0) % r != 0)
                if never != pred:
                    exc += 1
                if not pred:
                    hits = [m for m in range(r) if (2 - u * (v0 + M * m)) % r == 0]
                    if M % r != 0 and len(hits) != 1:
                        exc += 1
report("C2 rows kept off a progression of carries", exc)

# C3
exc = 0
for u in MULTS[::2]:
    for u2 in MULTS[::7]:
        if (2 - u) * (2 - u2) != (2 - u * u2) + 72 * k_of(u) * k_of(u2):
            exc += 1
        if k_of((2 - u) * (2 - u2)) != k_of(2 - u * u2) - 12 * k_of(u) * k_of(u2):
            exc += 1
        for r in ROWS[:12]:
            if (2 - u) % r == 0:
                kept = (2 - u * u2) % r == 0
                if kept != (k_of(u2) % r == 0):
                    exc += 1
                if (2 - u2) % r == 0 and kept:
                    exc += 1
report("C3 turn of a product", exc)

# C4
exc = 0
ex4 = []
for k in range(-400, 401):
    u = 1 - 6 * k
    w = 3 - 2 * u
    f = u * w * w
    if 2 - f != (2 - u) * (2 * u - 1) ** 2 or k_of(w) != -2 * k or k_of(f) != 144 * k ** 3 - 3 * k:
        exc += 1
    if (-f) * 2 != T(12 * k) - 2:
        exc += 1
    if k == 0:
        continue
    rows_img = set(factor(f)) | set(factor(2 - f))
    named = set(factor(u)) | set(factor(2 - u)) | set(factor(w)) | set(factor(2 - w))
    if not rows_img <= named:
        exc += 1
    if isprime(f) and isprime(2 - f):
        exc += 1
    if k in (1, 5):
        ex4.append((k, k_of(f), -f, f - 2))
report("C4 square step", exc, f"examples {ex4}")

# C5
exc = 0
mod9 = set()
ex5 = []
for n in range(-300, 301):
    if n == 0:
        continue
    X = 6 * n
    u = 1 - X
    g = (1 + u) * (2 - u) ** 2 - 1
    if k_of(g) != 36 * n ** 3 - 3 * n or 2 - g != (3 - u) * u * u - 1 or -g != T(X) - 1:
        exc += 1
    if (T(X) - 1 - 1) % (X + 1) ** 2 or (T(X) + 1 + 1) % (X - 1) ** 2:
        exc += 1
    if abs(n) <= 60:
        base = set(factor(X - 1)) | set(factor(X + 1))
        for p in set(factor(T(X) - 1)) | set(factor(T(X) + 1)):
            if p in base or p < 5:
                exc += 1
            if p % 9 not in (1, 8):
                exc += 1
            if (X % p) in (0, 1, 2, p - 1, p - 2):
                exc += 1
            mod9.add(p)
    if n in (1, 2, 3, 7):
        ex5.append((n, 36 * n ** 3 - 3 * n, T(X) - 1, factor(T(X) - 1), T(X) + 1, factor(T(X) + 1)))
report("C5 level step", exc, f"rows seen {len(mod9)}; examples {ex5}")

# C6
exc = 0
for n in range(-500, 501):
    m = 144 * n ** 3 - 3 * n
    if 36 * (2 * n) ** 3 - 3 * (2 * n) != 2 * m:
        exc += 1
report("C6 level image of column 2n = column 2m, m = square image of n", exc)

# C7: twin columns n <= 3000, next level
ex7 = []
exc = 0
for n in range(1, 3001):
    X = 6 * n
    if not (isprime(X - 1) and isprime(X + 1)):
        continue
    L, R = T(X) - 1, T(X) + 1
    if (L - 1) % (X + 1) ** 2 or (R + 1) % (X - 1) ** 2:
        exc += 1
    if n <= 50:
        fl, fr = factor(L), factor(R)
        ex7.append((n, len(fl) == 1, len(fr) == 1, [p % (X + 1) ** 2 == 1 for p in fl] if len(fl) > 1 else "prime"))
report("C7 twin base, next level", exc, f"first twin columns (n, left prime, right prime, rows = 1 mod (X+1)^2): {ex7[:10]}")

# C8 (a): rows of a twin image exceed every number of a smaller pair
exc = 0
for n in range(1, 20001):
    if isprime(6 * n - 1) and isprime(6 * n + 1):
        for m in (n - 1, n // 2, 1):
            if 1 <= m < n and not (6 * n - 1 > 6 * m + 1):
                exc += 1
report("C8 (a) twin image rows above smaller pairs' numbers", exc)


# C9 (c): walk from a blocker of a level image of a twin pair
def arrows(r):
    return sorted(set(factor(star(r) - 2)))


def ends(r, memo={}):
    if r in memo:
        return memo[r]
    if (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2)):
        res = frozenset({r if r % 6 == 5 else r - 2})
    else:
        res = frozenset().union(*[ends(t) for t in arrows(r)])
    memo[r] = res
    return res


inst = []
back = 0
total = 0
for n in range(1, 60):
    X = 6 * n
    if not (isprime(X - 1) and isprime(X + 1)):
        continue
    for p in set(factor(T(X) - 1)) | set(factor(T(X) + 1)):
        if p > N:
            continue
        total += 1
        e = ends(p)
        if X - 1 in e:
            back += 1
        elif len(inst) < 4:
            inst.append((n, X - 1, p, sorted(e)))
out.append(f"C9 (c) blockers of level images of twin pairs: {total}, walking back to the base pair: {back}; instances {inst}")
print("\n".join(out))
