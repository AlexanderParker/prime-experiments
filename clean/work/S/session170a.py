# Session 170, script a: record point 3, the gate (hold-out counts, square condition), and every object of the
# table computed on the core set (19 columns) and the hold-out (own level L = 2, 3, both members below F_L^3,
# both all-deep at L).
# Run: uv run --no-project --with sympy --with numpy python session170a.py > session170a_out.txt
import math
from math import gcd, isqrt
import numpy as np
from sympy import factorint, isprime, jacobi_symbol, Poly, symbols, factor_list, primitive_root

U64 = np.uint64
X = symbols("X")


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def powmod_vec(base, d, n):
    res = np.ones_like(n)
    bp = base % n
    dd = d.copy()
    for _ in range(33):
        bit = (dd & U64(1)).astype(bool)
        res = np.where(bit, (res * bp) % n, res)
        bp = (bp * bp) % n
        dd = dd >> U64(1)
    return res


def is_prime_vec(n):
    """deterministic Miller-Rabin for odd 5 <= n < 3215031751 (bases 2, 3, 5, 7)."""
    n = n.astype(U64)
    d = n - U64(1)
    s = np.zeros(n.shape, dtype=np.int64)
    while True:
        ev = (d & U64(1)) == 0
        if not ev.any():
            break
        d = np.where(ev, d >> U64(1), d)
        s += ev
    ok = np.ones(n.shape, dtype=bool)
    for a in (2, 3, 5, 7):
        x = powmod_vec(np.full(n.shape, a, dtype=U64), d, n)
        good = (x == 1) | (x == n - U64(1)) | (n == a)
        for r in range(1, int(s.max()) + 1):
            x = (x * x) % n
            good |= (x == n - U64(1)) & (r < s)
        ok &= good
    return ok


def Tpoly(x):
    return x * x * x - 3 * x


def v3(n):
    k = 0
    while n % 3 == 0:
        n //= 3
        k += 1
    return k


def fstr(m):
    f = factorint(m)
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))


def is_deep(m, L):
    M = 3 ** (L + 1)
    for p in factorint(m):
        if p < 5 or (p % M not in (1, M - 1)):
            return False
    return True


# ----------------------------------------------------------------------------------------------------------------
print("=" * 110)
print("Part 0. Record point 3: the one-divisibility count of S169 section 5.1, events against columns")
print("=" * 110)
print("Twin columns y = 3^k w of level >= k with 6y + 1 < F_k^3; bases n <= 200. A leg event: p = 6y - 1 or q = 6y + 1")
print("divides T^k(6n) - 1 or T^k(6n) + 1 (four events per column and base; p cannot divide both legs).")
NB = 200
print(f"{'k':>2} {'twins':>6} {'events':>7} {'cols>=1':>8} {'cols=2':>7} {'cols>=3':>8} {'expected events':>16}")
for k in range(1, 6):
    N = 6 * 3 ** k
    F3 = (N - 1) ** 3
    w = np.arange(1, (F3 - 2) // N + 1, dtype=np.int64)
    c = N * w
    c = c[c + 1 < F3]
    p = (c - 1).astype(U64)
    q = (c + 1).astype(U64)
    tw = is_prime_vec(p) & is_prime_vec(q)
    p, q = p[tw], q[tw]
    E1 = float(np.sum(2.0 * 3.0 ** k / p.astype(np.float64) + 2.0 * 3.0 ** k / q.astype(np.float64)))
    ev = c1 = c2 = c3 = 0
    for n in range(1, NB + 1):
        xp = np.full(p.shape, 6 * n, dtype=U64) % p
        xq = np.full(q.shape, 6 * n, dtype=U64) % q
        for _ in range(k):
            t = (((xp * xp) % p) * xp) % p
            xp = (t + p - (U64(3) * xp) % p) % p
            t = (((xq * xq) % q) * xq) % q
            xq = (t + q - (U64(3) * xq) % q) % q
        cnt = ((xp == 1).astype(np.int64) + (xp == p - U64(1)) + (xq == 1) + (xq == q - U64(1)))
        ev += int(cnt.sum())
        c1 += int((cnt >= 1).sum())
        c2 += int((cnt == 2).sum())
        c3 += int((cnt >= 3).sum())
    print(f"{k:>2} {len(p):>6} {ev:>7} {c1:>8} {c2:>7} {c3:>8} {NB * E1:>16.1f}")
print()

# ----------------------------------------------------------------------------------------------------------------
print("=" * 110)
print("Part 1. Gate: the hold-out at L = 2 and L = 3")
print("=" * 110)
print("Columns 6y with v_3(y) = L exactly, both members below F_L^3, both all-deep at L (every prime factor = +-1 mod")
print("3^(L+1)). Factored completely by a smallest-prime-factor sieve to F_3^3 (no cap).")
LIM = (6 * 27 - 1) ** 3 + 3
spf = np.zeros(LIM, dtype=np.int32)
for pp in range(2, isqrt(LIM) + 1):
    if spf[pp] == 0:
        seg = spf[pp * pp::pp]
        seg[seg == 0] = pp
        spf[pp * pp::pp] = seg


def factor_spf(m):
    out = []
    while m > 1:
        pp = int(spf[m])
        if pp == 0:
            pp = m
        out.append(pp)
        m //= pp
    return out


HOLD = {}
for L in (2, 3):
    N = 6 * 3 ** L
    F = N - 1
    F2, F3 = F * F, F ** 3
    M = 3 ** (L + 1)
    cols = []
    w = 1
    while N * w + 1 < F3:
        if w % 3:
            fm = factor_spf(N * w - 1)
            fp = factor_spf(N * w + 1)
            if all(f % M in (1, M - 1) for f in fm) and all(f % M in (1, M - 1) for f in fp):
                kind = "twin" if (len(fm) == 1 and len(fp) == 1) else "tooth"
                zone = "window" if N * w + 1 < F2 else "band"
                cols.append((N * w, w, kind, zone, fm, fp))
        w += 1
    HOLD[L] = cols
    nt = sum(1 for c in cols if c[2] == "twin")
    nto = sum(1 for c in cols if c[2] == "tooth")
    nwin = sum(1 for c in cols if c[3] == "window")
    nwin_tooth = sum(1 for c in cols if c[3] == "window" and c[2] == "tooth")
    print(f"L = {L}: N = {N}, F^2 = {F2}, F^3 = {F3}: {len(cols)} columns ({nt} twin, {nto} tooth); window {nwin} "
          f"(teeth there: {nwin_tooth}), band {len(cols) - nwin}")
    print("   tooth columns (6y: tooth member = factors; other member):")
    for c in cols:
        if c[2] == "tooth":
            tm = (c[0] - 1, c[4]) if len(c[4]) > 1 else (c[0] + 1, c[5])
            om = c[0] + 1 if len(c[4]) > 1 else c[0] - 1
            both = len(c[4]) > 1 and len(c[5]) > 1
            print(f"     {c[0]}: {tm[0]} = {' * '.join(map(str, tm[1]))}; {om}{' (both members teeth)' if both else ''}")
MAN2 = [5778, 8640, 11448, 17442, 29538, 40122, 44172, 45738, 51462, 68742, 86562, 88182, 88398, 96660, 100170, 105840,
        137322, 141372, 145530]
mine2 = [c[0] for c in HOLD[2] if c[2] == "tooth"]
print(f"L = 2 tooth list against the manager's 19: identical = {mine2 == MAN2}")
print()

# ----------------------------------------------------------------------------------------------------------------
print("=" * 110)
print("Part 2. The core set (19 columns of session169.md section 2.3)")
print("=" * 110)
CORE = [(2, 108), (2, 270), (2, 1998), (2, 2970), (2, 4482), (2, 5778), (2, 17442), (2, 128520), (3, 810), (3, 103842),
        (3, 1259388), (3, 3531600), (3, 3776868), (4, 32562), (4, 1592622), (4, 12991752), (4, 19030788),
        (4, 107353512), (5, 386370)]
core_cols = []
for L, c6 in CORE:
    N = 6 * 3 ** L
    y = c6 // 6
    F = N - 1
    ok = v3(y) == L and c6 + 1 < F ** 3 and is_deep(c6 - 1, L) and is_deep(c6 + 1, L)
    fm = [p for p, e in factorint(c6 - 1).items() for _ in range(e)]
    fp = [p for p, e in factorint(c6 + 1).items() for _ in range(e)]
    kind = "twin" if len(fm) == 1 and len(fp) == 1 else "tooth"
    zone = "window" if c6 + 1 < F * F else "band"
    core_cols.append((L, c6, c6 // N, kind, zone, fm, fp))
    print(f"L = {L} 6y = {c6:>10} w = {c6 // N:>7} own level, below F^3, all-deep: {ok}; {kind:5} {zone:6} "
          f"{c6 - 1} = {fstr(c6 - 1)}; {c6 + 1} = {fstr(c6 + 1)}")
print(f"core: {sum(1 for c in core_cols if c[3] == 'twin')} twin, {sum(1 for c in core_cols if c[3] == 'tooth')} tooth, "
      f"{sum(1 for c in core_cols if c[4] == 'window')} in the window")
print()

# all columns to test: (set, L, 6y, w, kind, zone, factors of 6y - 1, factors of 6y + 1)
ALL = [("core", c[0], c[1], c[2], c[3], c[4], c[5], c[6]) for c in core_cols]
for L in (2, 3):
    for c in HOLD[L]:
        ALL.append(("hold", L, c[0], c[1], c[2], c[3], c[4], c[5]))

# ----------------------------------------------------------------------------------------------------------------
print("=" * 110)
print("Part 3. The square condition (reference row; Brillhart-Lehmer-Selfridge 1975, Theorem 5)")
print("=" * 110)
print("Member m = N^2 o + N f + s, s = +-1, standard form 0 <= f < N and signed form (o + 1, f - N). The condition: in one")
print("form, o >= 1 and f^2 - 4o (s = +1) or f^2 + 4o (s = -1) is a square r^2 giving a, b >= 1 with a b = o; then")
print("m = (aN + e)(bN + e) (s = +1, e = sign f) or (aN + 1)(bN - 1) (s = -1, f = b - a). The product is checked.")


def square_cond(m, N):
    s = 1 if m % N == 1 else -1
    w = (m - s) // N
    o, f = divmod(w, N)
    hits = []
    for oo, ff, form in ((o, f, "std"), (o + 1, f - N, "signed")):
        if oo < 1:
            continue
        disc = ff * ff - 4 * oo if s == 1 else ff * ff + 4 * oo
        if disc < 0:
            continue
        r = isqrt(disc)
        if r * r != disc:
            continue
        if s == 1:
            S = abs(ff)
            if ff == 0 or (S - r) % 2 or S - r < 2:
                continue
            a, b, e = (S - r) // 2, (S + r) // 2, (1 if ff > 0 else -1)
            if a * b != oo:
                continue
            fac = (a * N + e, b * N + e)
        else:
            if (ff + r) % 2:
                continue
            b, a = (ff + r) // 2, (r - ff) // 2
            if a < 1 or b < 1 or a * b != oo:
                continue
            fac = (a * N + 1, b * N - 1)
        assert fac[0] * fac[1] == m
        hits.append((form, oo, ff, fac))
    return hits


tally = {}
core_sq = {}
for st, L, c6, w, kind, zone, fm, fp in ALL:
    N = 6 * 3 ** L
    for m, fl in ((c6 - 1, fm), (c6 + 1, fp)):
        mtype = "prime" if len(fl) == 1 else "tooth"
        h = square_cond(m, N)
        key = (st, L, zone, mtype, bool(h))
        tally[key] = tally.get(key, 0) + 1
        if st == "core":
            core_sq[m] = h
print("Core members where the condition holds:")
for m, h in core_sq.items():
    if h:
        print(f"   {m}: " + "; ".join(f"{fo} form o = {oo}, f = {ff}: {fa[0]} * {fa[1]}" for fo, oo, ff, fa in h))
print("Tally (set, L, zone, member type, condition holds): count")
for k in sorted(tally):
    print(f"   {k}: {tally[k]}")
print()

# ----------------------------------------------------------------------------------------------------------------
print("=" * 110)
print("Part 4. The objects, computed on every member of the core and the hold-out")
print("=" * 110)


def in_strip(w, N):
    o0 = w // N
    for o in (o0 - 1, o0, o0 + 1):
        if o >= 1 and abs(w - o * N) <= o + 1:
            return True
    return False


def digits(m, b):
    d = []
    while m:
        d.append(m % b)
        m //= b
    return d


def B_parity(m, b):
    d = digits(m, b)
    poly = sum(int(c) * X ** i for i, c in enumerate(d))
    _, fl = factor_list(poly)
    r = sum(e for f, e in fl if Poly(f, X).degree() >= 1)
    return -1 if r % 2 else 1, r


def lucas_U(P, Q, k, m):
    """U_k(P, Q) mod m by 2 x 2 matrix powers."""
    def mul(A, B):
        return [[(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % m, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % m],
                [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % m, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % m]]
    R = [[1, 0], [0, 1]]
    A = [[P % m, (-Q) % m], [1, 0]]
    while k:
        if k & 1:
            R = mul(R, A)
        A = mul(A, A)
        k >>= 1
    return R[1][0]


def fixed_witness(c6):
    up = c6 + 1
    lo = c6 - 1
    fa = pow(2, c6, up) == 1
    if jacobi_symbol(5, lo) == -1:
        P, Q = 1, -1
    else:
        Q = 2
        while not (gcd(Q, lo) == 1 and jacobi_symbol((1 - 4 * Q) % lo, lo) == -1):
            Q += 1
        P = 1
    fl = lucas_U(P, Q, lo + 1, lo) == 0
    return fa, fl


def ck_cert(c6):
    """Full certificates through the index 6y (fully factored): Pocklington N - 1 for 6y + 1, Morrison N + 1 for
    6y - 1. Returns (upper certified, lower certified)."""
    qs = list(factorint(c6).keys())
    up = c6 + 1
    upc = True
    for q in qs:
        found = False
        for a in range(2, 300):
            if pow(a, up - 1, up) == 1 and gcd(pow(a, (up - 1) // q, up) - 1, up) == 1:
                found = True
                break
        if not found:
            upc = False
            break
    lo = c6 - 1
    loc = True
    pairs = [(P, Q) for P in range(1, 25) for Q in (-1, 1, -2, 2, -3, 3, -5, 5) if P * P - 4 * Q != 0]
    pairs = [(P, Q) for P, Q in pairs if gcd(Q, lo) == 1 and jacobi_symbol((P * P - 4 * Q) % lo, lo) == -1][:40]
    for q in qs:
        found = False
        for P, Q in pairs:
            if lucas_U(P, Q, lo + 1, lo) == 0 and gcd(lucas_U(P, Q, (lo + 1) // q, lo), lo) == 1:
                found = True
                break
        if not found:
            loc = False
            break
    return upc, loc


def fp2_mul(a, b, p, nu):
    return ((a[0] * b[0] + a[1] * b[1] * nu) % p, (a[0] * b[1] + a[1] * b[0]) % p)


def fp2_pow(a, e, p, nu):
    r = (1, 0)
    while e:
        if e & 1:
            r = fp2_mul(r, a, p, nu)
        a = fp2_mul(a, a, p, nu)
        e >>= 1
    return r


ROOTCACHE = {}


def roots_m1(p, L):
    """roots of T^L(x) = -1 mod a prime p = +-1 mod 3^(L+1): x = t^k + t^-k, t of order 3^(L+1), 3 not | k."""
    key = (p, L)
    if key in ROOTCACHE:
        return ROOTCACHE[key]
    M = 3 ** (L + 1)
    xs = set()
    if (p - 1) % M == 0:
        for g in range(2, 10000):
            t = pow(g, (p - 1) // M, p)
            if pow(t, M // 3, p) != 1:
                break
        ti = pow(t, -1, p)
        for k in range(1, M):
            if k % 3:
                xs.add((pow(t, k, p) + pow(ti, k, p)) % p)
    else:
        assert (p + 1) % M == 0
        nu = 2
        while jacobi_symbol(nu, p) != -1:
            nu += 1
        for c in range(1, 10000):
            den = (c * c - nu) % p
            inv = pow(den, -1, p)
            z = fp2_mul((c, p - 1), (c * inv % p, (p - 1) * inv % p), p, nu)  # conj(a)/a, norm 1
            t = fp2_pow(z, (p + 1) // M, p, nu)
            if fp2_pow(t, M // 3, p, nu) != (1, 0):
                break
        for k in range(1, M):
            if k % 3:
                xs.add(2 * fp2_pow(t, k, p, nu)[0] % p)
    xs = sorted(xs)
    assert len(xs) == 3 ** L, (p, L, len(xs))
    for x in xs:
        z = x
        for _ in range(L):
            z = (z * z * z - 3 * z) % p
        assert z == p - 1
    ROOTCACHE[key] = xs
    return xs


def crt_list(res_lists, mods):
    """all CRT combinations, as a numpy int64 array mod prod(mods)."""
    acc = np.array(res_lists[0], dtype=object)
    mod = mods[0]
    for rl, mm in zip(res_lists[1:], mods[1:]):
        inv = pow(mod, -1, mm)
        new = []
        for a in acc:
            for b in rl:
                new.append(a + mod * (((b - a) * inv) % mm))
        acc = np.array(new, dtype=object)
        mod *= mm
    return [int(a) for a in acc], mod


def hensel(xs, p, e, L, val):
    """lift simple roots of T^L(x) = val mod p to mod p^e."""
    out = []
    for x in xs:
        mod = p
        for _ in range(e - 1):
            mod *= p
            z, der = x, 1
            for _ in range(L):
                der = der * (3 * z * z - 3) % mod
                z = (z * z * z - 3 * z) % mod
            assert der % p
            x = (x - (z - val) * pow(der, -1, mod)) % mod
        out.append(x)
    return out


def roots_member(m, fl, L, val):
    """roots of T^L(x) = val (+-1) mod m = product of the primes fl (each deep at L, repeats allowed)."""
    lists, mods = [], []
    for p in sorted(set(fl)):
        e = fl.count(p)
        r = roots_m1(p, L)
        r = r if val == -1 else sorted((p - x) % p for x in r)
        lists.append(hensel(r, p, e, L, val))
        mods.append(p ** e)
    xs, mod = crt_list(lists, mods)
    assert mod == m
    for x in xs[:5]:
        z = x
        for _ in range(L):
            z = (z * z * z - 3 * z) % m
        assert z == val % m
    return xs


def cheb_U(n, r, m):
    if n == 0:
        return 1
    u0, u1 = 1, r % m
    for _ in range(n - 1):
        u0, u1 = u1, (r * u1 - u0) % m
    return u1


def index_prime(gens, m):
    f = factorint(m - 1)
    idx = 1
    for l, e in f.items():
        kmin = e
        for g in gens:
            kk = 0
            while kk < e and pow(g, (m - 1) // l ** (kk + 1), m) == 1:
                kk += 1
            kmin = min(kmin, kk)
            if kmin == 0:
                break
        idx *= l ** kmin
    return idx


DLOG = {}


def dlog_table(p):
    if p not in DLOG:
        g = primitive_root(p)
        t = np.zeros(p, dtype=np.int64)
        x = 1
        for k in range(p - 1):
            t[x] = k
            x = x * g % p
        DLOG[p] = t
    return DLOG[p]


def index_tooth(m, fl, L):
    """[(Z/m)* : image of -1 and the cyclotomic units], m = p1 p2, for every relative Galois twist; (min, max)."""
    p1, p2 = fl
    M = 3 ** (L + 1)
    avals = [a for a in range(2, (M - 1) // 2 + 1) if a % 3]
    d1, d2 = dlog_table(p1), dlog_table(p2)
    r1 = roots_m1(p1, L)[0]
    out = []
    for r2 in roots_m1(p2, L):
        vecs = [(int(d1[p1 - 1]), int(d2[p2 - 1]))]
        for a in avals:
            vecs.append((int(d1[cheb_U(a - 1, r1, p1)]), int(d2[cheb_U(a - 1, r2, p2)])))
        vecs += [(p1 - 1, 0), (0, p2 - 1)]
        g = 0
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                g = gcd(g, vecs[i][0] * vecs[j][1] - vecs[i][1] * vecs[j][0])
        out.append(g)
    return min(out), max(out)


def index_cyclic(gens, m, phi):
    f = factorint(phi)
    idx = 1
    for l, e in f.items():
        kmin = e
        for g in gens:
            kk = 0
            while kk < e and pow(g, phi // l ** (kk + 1), m) == 1:
                kk += 1
            kmin = min(kmin, kk)
            if kmin == 0:
                break
        idx *= l ** kmin
    return idx


def unit_index(m, fl, L):
    M = 3 ** (L + 1)
    avals = [a for a in range(2, (M - 1) // 2 + 1) if a % 3]
    if len(fl) == 1:
        r = roots_m1(m, L)[0]
        gens = [m - 1] + [cheb_U(a - 1, r, m) for a in avals]
        i = index_prime(gens, m)
        return (i, i)
    if fl[0] == fl[1]:  # a square tooth p^2: (Z/p^2)* is cyclic of order p(p - 1)
        p = fl[0]
        r = roots_member(m, fl, L, -1)[0]
        gens = [m - 1] + [cheb_U(a - 1, r, m) for a in avals]
        i = index_cyclic(gens, m, p * (p - 1))
        return (i, i)
    return index_tooth(m, fl, L)


def least_base(c6, fm, fp, L):
    p, q = c6 - 1, c6 + 1
    xp = roots_member(p, fm, L, +1)   # T^L(6n) = 1 mod p
    xq = roots_member(q, fp, L, -1)   # T^L(6n) = -1 mod q
    i6p, i6q = pow(6, -1, p), pow(6, -1, q)
    npv = np.array([x * i6p % p for x in xp], dtype=np.int64)
    nqv = np.array([x * i6q % q for x in xq], dtype=np.int64)
    pinv = pow(p, -1, q)
    best = None
    for a in npv.tolist():
        t = ((nqv - a) % q) * pinv % q
        cand = a + p * t
        cand = np.where(cand == 0, p * q, cand)
        mn = int(cand.min())
        best = mn if best is None or mn < best else best
    n = best
    # check DTA: T^L(6n) = 6y mod pq
    z = 6 * n % (p * q)
    for _ in range(L):
        z = (z * z * z - 3 * z) % (p * q)
    assert z == c6 % (p * q)
    return n, len(xp) * len(xq)


rows = []
for st, L, c6, w, kind, zone, fm, fp in ALL:
    N = 6 * 3 ** L
    Fb = N - 1
    strip = in_strip(w, N)
    Bn = [B_parity(m, N)[0] for m in (c6 - 1, c6 + 1)]
    B6 = [B_parity(m, 6)[0] for m in (c6 - 1, c6 + 1)]
    fa, fl_ = fixed_witness(c6)
    ckup, cklo = ck_cert(c6)
    # roots constructed per prime factor (Hensel at a square), combined by CRT
    Rm = len(roots_member(c6 - 1, fm, L, +1))
    Rp = len(roots_member(c6 + 1, fp, L, -1))
    Em = sum(2 * len(roots_member(c6 - 1, fm, k, -1)) for k in range(1, L + 1))
    Ep = sum(2 * len(roots_member(c6 + 1, fp, k, -1)) for k in range(1, L + 1))
    n, ncls = least_base(c6, fm, fp, L)
    rr = n * 9 ** L / ((c6 - 1) * (c6 + 1))
    im = unit_index(c6 - 1, fm, L)
    ip = unit_index(c6 + 1, fp, L)
    sq = bool(square_cond(c6 - 1, N)) or bool(square_cond(c6 + 1, N))
    rows.append(dict(st=st, L=L, c6=c6, w=w, kind=kind, zone=zone, strip=strip, Bn=Bn, B6=B6, fa=fa, fl=fl_,
                     ck=(ckup, cklo), R=(Rm, Rp), E=(Em, Ep), n=n, ncls=ncls, r=rr, idx=(im, ip), sq=sq,
                     fm=fm, fp=fp))

# brute-force check of the root and edge counts at L = 2 (every member below F_2^3 = 148877)
print("Check at L = 2 by direct evaluation over all x mod m (root counts of T^2(x) = -+1 and edge residues, levels 1..2):")
bad = 0
for r_ in rows:
    if r_["L"] != 2:
        continue
    for m, val, Rexp, Eexp in ((r_["c6"] - 1, 1, r_["R"][0], r_["E"][0]), (r_["c6"] + 1, -1, r_["R"][1], r_["E"][1])):
        x = np.arange(m, dtype=np.int64)
        t1 = (x * x % m * x - 3 * x) % m
        t2 = (t1 * t1 % m * t1 - 3 * t1) % m
        R = int(np.sum(t2 == (val % m)))
        E = int(np.sum((t1 == 1) | (t1 == m - 1) | (t2 == 1) | (t2 == m - 1)))
        if R != Rexp or E != Eexp:
            bad += 1
            print("   mismatch", m, R, Rexp, E, Eexp)
print(f"   members checked: {2 * sum(1 for r_ in rows if r_['L'] == 2)}, mismatches: {bad}")
print()

print("Core table (one row per column; per member: left / right):")
print(" L         6y      w kind  zone   strip  B(base N) B(base 6) fixed-wit CK-cert   roots(T^L=-+1) edges     "
      "classes    least n             r      unit index        square")
for r_ in rows:
    if r_["st"] != "core":
        continue
    print(f"{r_['L']:>2} {r_['c6']:>10} {r_['w']:>6} {r_['kind']:5} {r_['zone']:6} {str(r_['strip']):5}  "
          f"{r_['Bn'][0]:+d}/{r_['Bn'][1]:+d}     {r_['B6'][0]:+d}/{r_['B6'][1]:+d}     "
          f"{int(r_['fl'])}/{int(r_['fa'])}       {int(r_['ck'][1])}/{int(r_['ck'][0])}       "
          f"{r_['R'][0]}/{r_['R'][1]:<10} {r_['E'][0]}/{r_['E'][1]:<8} {r_['ncls']:<10} {r_['n']:<18} {r_['r']:8.4f}  "
          f"{r_['idx'][0]}/{r_['idx'][1]}   {r_['sq']}")
print("(fixed-wit and CK-cert: lower member 6y - 1 / upper member 6y + 1; 1 = passes / certified. unit index: (min, max)")
print(" over the relative Galois twists at a tooth member; a single value at a prime member.)")
print()


def summarize(name, pred, sets):
    """pred(row) -> True means 'the rule says twin'. Report exceptions both ways per set."""
    print(f"  {name}")
    for label, sel in sets:
        rs = [r_ for r_ in rows if sel(r_)]
        tw = [r_ for r_ in rs if r_["kind"] == "twin"]
        to = [r_ for r_ in rs if r_["kind"] == "tooth"]
        twx = [r_["c6"] for r_ in tw if not pred(r_)]
        tox = [r_["c6"] for r_ in to if pred(r_)]
        print(f"    {label}: twin columns {len(tw)}, rule says twin at {len(tw) - len(twx)} (exceptions {len(twx)}); "
              f"tooth columns {len(to)}, rule says twin at {len(tox)} (exceptions {len(tox)})")
        if twx:
            print(f"      twin exceptions: {twx}")
        if tox:
            print(f"      tooth exceptions: {tox}")


SETS = [("core", lambda r_: r_["st"] == "core"),
        ("hold-out L = 2, window", lambda r_: r_["st"] == "hold" and r_["L"] == 2 and r_["zone"] == "window"),
        ("hold-out L = 2, band", lambda r_: r_["st"] == "hold" and r_["L"] == 2 and r_["zone"] == "band"),
        ("hold-out L = 3, window", lambda r_: r_["st"] == "hold" and r_["L"] == 3 and r_["zone"] == "window"),
        ("hold-out L = 3, band", lambda r_: r_["st"] == "hold" and r_["L"] == 3 and r_["zone"] == "band")]

print("Pre-registered rules, each 'the rule says twin' (exceptions both ways):")
summarize("R0 square condition: twin iff the condition holds at neither member", lambda r_: not r_["sq"], SETS)
summarize("R1 strip (tooth_strip): twin iff w lies in no strip |w - oN| <= o + 1", lambda r_: not r_["strip"], SETS)
summarize("R2 digit parity B, base N_L: twin iff B = -1 at both members", lambda r_: r_["Bn"] == [-1, -1], SETS)
summarize("R3 digit parity B, base 6: twin iff B = -1 at both members", lambda r_: r_["B6"] == [-1, -1], SETS)
summarize("R4 CK fixed witnesses (line Y): twin iff 2^(6y) = 1 mod 6y + 1 and U_(6y) = 0 mod 6y - 1",
          lambda r_: r_["fa"] and r_["fl"], SETS)
summarize("R5 CK certificate through the factored index 6y: twin iff both members certified",
          lambda r_: r_["ck"][0] and r_["ck"][1], SETS)
summarize("R6 root count: twin iff T^L(x) = 1 mod 6y - 1 and T^L(x) = -1 mod 6y + 1 have 3^L roots each",
          lambda r_: r_["R"] == (3 ** r_["L"], 3 ** r_["L"]), SETS)
summarize("R7 edge residues: twin iff each member has 3^(L+1) - 3 edge residues (levels 1..L)",
          lambda r_: r_["E"] == (3 ** (r_["L"] + 1) - 3, 3 ** (r_["L"] + 1) - 3), SETS)
summarize("R8 DTA base classes: twin iff the base classes mod 36y^2 - 1 number 9^L", lambda r_: r_["ncls"] == 9 ** r_["L"],
          SETS)
summarize("R9 unit index: twin iff index 1 at both members (min over twists at a tooth)",
          lambda r_: r_["idx"][0][0] == 1 and r_["idx"][1][0] == 1, SETS)
print()

print("R10 least DTA base, r = n 9^L / (36y^2 - 1) (no rule from the definition; the values by kind, each column once):")
_seen = set()
UNIQ = [r_ for r_ in rows if not (r_["c6"] in _seen or _seen.add(r_["c6"]))]
for L in (2, 3, 4, 5):
    for kind in ("twin", "tooth"):
        v = sorted(r_["r"] for r_ in UNIQ if r_["L"] == L and r_["kind"] == kind and r_["zone"] == "band")
        if v:
            print(f"   L = {L} band {kind:5}: {len(v):>4} columns; min {v[0]:.5f}, median {v[len(v) // 2]:.5f}, "
                  f"max {v[-1]:.5f}, mean {sum(v) / len(v):.5f}")
tw_r = [r_["r"] for r_ in UNIQ if r_["kind"] == "twin" and r_["zone"] == "band"]
to_r = [r_["r"] for r_ in UNIQ if r_["kind"] == "tooth"]
print(f"   overlap: tooth r above the least twin r: {sum(1 for x in to_r if x > min(tw_r))} of {len(to_r)}; twin r below "
      f"the largest tooth r: {sum(1 for x in tw_r if x < max(to_r))} of {len(tw_r)}")
print()

print("R11 unit index values (prime members and tooth members, per set):")
for L in (2, 3):
    pr = {}
    tt = {}
    for r_ in rows:
        if r_["L"] != L or r_["st"] != "hold":
            continue
        for (i0, i1), fl in ((r_["idx"][0], r_["fm"]), (r_["idx"][1], r_["fp"])):
            if len(fl) == 1:
                pr[i0] = pr.get(i0, 0) + 1
            else:
                tt[(i0, i1)] = tt.get((i0, i1), 0) + 1
    print(f"   L = {L}: prime members by index {dict(sorted(pr.items()))}; tooth members by (min, max) over twists "
          f"{dict(sorted(tt.items()))}")
    for r_ in rows:
        if r_["L"] == L and r_["st"] == "hold":
            for (i0, i1), fl, m in ((r_["idx"][0], r_["fm"], r_["c6"] - 1), (r_["idx"][1], r_["fp"], r_["c6"] + 1)):
                if len(fl) == 1 and i0 > 1:
                    print(f"      prime member {m} (6y = {r_['c6']}): index {i0}")
print()

print("R12 sizes: members of band columns by kind (min, max of 6y):")
for L in (2, 3):
    for kind in ("twin", "tooth"):
        v = [r_["c6"] for r_ in rows if r_["L"] == L and r_["st"] == "hold" and r_["kind"] == kind and r_["zone"] == "band"]
        print(f"   L = {L} band {kind:5}: {len(v)} columns, 6y from {min(v)} to {max(v)}")
print()

print("Hold-out table (one row per column): set L 6y w kind zone strip Bn B6 fixed-wit CK-cert classes r unit-index square")
for r_ in rows:
    if r_["st"] != "hold":
        continue
    print(f"{r_['L']} {r_['c6']:>8} {r_['w']:>6} {r_['kind']:5} {r_['zone']:6} {int(r_['strip'])} "
          f"{r_['Bn'][0]:+d}{r_['Bn'][1]:+d} {r_['B6'][0]:+d}{r_['B6'][1]:+d} {int(r_['fl'])}{int(r_['fa'])} "
          f"{int(r_['ck'][1])}{int(r_['ck'][0])} {r_['ncls']:>6} {r_['r']:.4f} "
          f"{r_['idx'][0][0]},{r_['idx'][0][1]}/{r_['idx'][1][0]},{r_['idx'][1][1]} {int(r_['sq'])}")
print()

print("Producer instances on the record (towers): T^2(3) =", Tpoly(Tpoly(3)), "; S^2(2) =",
      (lambda s: 3 * s ** 3 - 3 * s)(3 * 2 ** 3 - 3 * 2), "; T(108) =", Tpoly(108))
