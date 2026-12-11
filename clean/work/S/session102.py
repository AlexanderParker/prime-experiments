"""Session 102 checks: a whole walk as one trace and one offset (K63). From a row p of the base n at level k
(split -N_k = p* c on side N, N'_k = p* c on side N', c = 1 - 6t), walks of length 0, 1, 2 through prime rows (each
next row a prime >= 5 of the previous row's mirror slot 2 - row*). The end member is 2 - (last row)*. Every prime r of
the end member reads n through Z_w = 1 - wE c (side N) or wE c - 1 (side N')."""
from sympy import factorint, isprime, jacobi_symbol

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def v3(k):
    e = 0
    while k % 3 == 0:
        k //= 3
        e += 1
    return e


def lucV(a, m, r):
    v0, v1 = 2 % r, a % r
    for bit in bin(m)[2:]:
        if bit == "1":
            v0, v1 = (v0 * v1 - a) % r, (v1 * v1 - 2) % r
        else:
            v0, v1 = (v0 * v0 - 2) % r, (v0 * v1 - a) % r
    return v0


FAC = {}


def fac(m):
    m = abs(m)
    if m not in FAC:
        FAC[m] = factorint(m)
    return FAC[m]


def order(a, r):
    eps = jacobi_symbol((a * a - 4) % r, r)
    if eps == 0:
        return None
    e = r - eps
    m = e
    for f in fac(e):
        while m % f == 0 and lucV(a, m // f, r) == 2 % r:
            m //= f
    return m


def level_row(a, r):
    o = order(a % r, r)
    if o is None:
        return None
    s = "N'"
    if o % 2 == 0:
        o //= 2
        s = "N"
    j = v3(o)
    if o != 3 ** j or j < 1:
        return None
    return (j - 1, s)


def predicted(Z, k, r, e_r):
    if (Z + 2) % r == 0:
        return ("<k", "N")
    if (Z - 2) % r == 0:
        return ("<k", "N'")
    z = Z % r
    for j in range(e_r + 2):
        if (z - 1) % r == 0:
            return (k + j, "N")
        if (z + 1) % r == 0:
            return (k + j, "N'")
        z = T(z) % r
    return None


def wE(word):
    v = 2
    for kk in reversed(word):
        v = 2 - (1 - 6 * kk) * v
    return v


def signed(p):
    return p if p % 6 == 1 else -p


def twin_member(r):
    return (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2))


twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
tests = exc = ident_exc = 0
zero_off = []
hits = {}
twin_hits = []
for n in twins:
    X = 6 * n
    for k in (1, 2):
        if (k == 1 and n > 300) or (k == 2 and n > 20):
            continue
        Y = X
        for _ in range(k):
            Y = T(Y)
        for side, V in (("N", -(Y - 1)), ("N'", Y + 1)):
            for p in fac(V):
                if p < 5:
                    continue
                ps = signed(p)
                c = V // ps
                t = (1 - c) // 6
                frontier = [(ps, [])]
                for length in range(3):
                    nxt = []
                    for cur, word in frontier:
                        E = 2 - cur
                        W = wE(word)
                        Z = 1 - W * c if side == "N" else W * c - 1
                        ident_exc += (Y - Z) % E != 0
                        off = 2 - W * c if side == "N" else W * c - 2
                        if off == 0:
                            zero_off.append((n, k, side, p, t, tuple(word)))
                        for r in fac(E):
                            if r < 5:
                                continue
                            nxt.append((signed(r), word + [(1 - E // signed(r)) // 6]))
                            if (X * X - 4) % r == 0 or (X * X - 1) % r == 0:
                                continue
                            tests += 1
                            actual = level_row(X, r)
                            pred = predicted(Z, k, r, v3(r * r - 1))
                            if actual is None or actual[0] == 0:
                                ok = pred is None
                            elif actual[0] < k:
                                ok = pred == ("<k", actual[1])
                            else:
                                ok = pred == actual
                            exc += not ok
                            if actual is not None and actual[0] >= 1:
                                new = r != p and (ps - 2) % r != 0
                                key = (length, "t=0" if t == 0 else "t!=0",
                                       "<k" if actual[0] < k else actual[0] - k, "new" if new else "seen at length 0")
                                hits[key] = hits.get(key, 0) + 1
                                if r > X + 2 and twin_member(r) and new:
                                    twin_hits.append((n, k, side, p, t, tuple(word), r, actual))
                    frontier = nxt if length < 2 else []
say(f"C1: twin bases n <= 300 (k = 1), n <= 20 (k = 2); walks of length 0, 1, 2 from every row; end-member primes "
    f"tested: {tests}; status read from Z_w differs from the order: {exc}; identity Y = Z_w mod end member fails: "
    f"{ident_exc}")
zs = sorted(set((z[4], z[5]) for z in zero_off))
say(f"C2: walks with offset 0: {len(zero_off)}; distinct (t, word): {zs}")
say(f"C3: 'seen at length 0' means r = p or r divides p* - 2 (a detour through a two-cycle returns there)")
say(f"C3: hits by (walk length, t class, level - k): {sorted(hits.items(), key=str)}")
say(f"C3: twin members above R that are rows of n, reached only by a walk of length >= 1 (r not p and not a prime of p's own mirror slot): {len(twin_hits)}")
for th in twin_hits[:12]:
    say(f"   {th}")
with open("session102_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
