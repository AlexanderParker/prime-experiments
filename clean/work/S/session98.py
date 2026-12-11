"""Session 98 checks: the gate tree of a prime r (layers, the layer map, the mirror), the twin pair (equal depth,
the column law), the pair form F_k(n, m), the level-1 triangle and its Moebius map, and the holds of twin pairs on
twin bases (one leg, both legs)."""
from collections import Counter
from sympy import factorint, isprime, jacobi_symbol, primerange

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


def order(a, r):
    D = a * a - 4
    eps = jacobi_symbol(D % r, r)
    if eps == 0:
        return None
    e = r - eps
    if e not in FAC:
        FAC[e] = factorint(e)
    m = e
    for f in FAC[e]:
        while m % f == 0 and lucV(a, m // f, r) == 2 % r:
            m //= f
    return m


def layer_of(x, r, emax):
    """(j, side) with T^(j-1)(x) = 1 (side N) or -1 (side N') mod r, else None (K58: at most one such j)."""
    y = x % r
    for j in range(1, emax + 3):
        if y == 1:
            return (j, "N")
        if y == r - 1:
            return (j, "N'")
        y = (y * y * y - 3 * y) % r
    return None


# ---- A / F1: layers of every prime 5 <= r < 3000
primes = list(primerange(5, 3000))
bad_range = bad_size = bad_map = bad_neg = 0
for r in primes:
    e = v3(r * r - 1)
    lay = {}
    for x in range(r):
        lay[x] = layer_of(x, r, e)
    js = sorted({v[0] for v in lay.values() if v})
    if js != list(range(1, e + 1)):
        bad_range += 1
    for j in range(2, e + 1):
        cls = [x for x in range(r) if lay[x] and lay[x][0] == j]
        if len(cls) != 2 * 3 ** (j - 1):
            bad_size += 1
        img = Counter(T(x) % r for x in cls)
        lower = {x for x in range(r) if lay[x] and lay[x][0] == j - 1}
        if set(img) != lower or any(c != 3 for c in img.values()):
            bad_map += 1
        for x in cls:
            if lay[x][1] != lay[x][1]:
                pass
            if lay[(-x) % r] is None or lay[(-x) % r][0] != j or lay[(-x) % r][1] == lay[x][1]:
                bad_neg += 1
        for x in cls:
            if T(x) % r not in lower or lay[T(x) % r][1] != lay[x][1]:
                bad_map += 1
say(f"A: primes 5 <= r < 3000: {len(primes)}; layer range not 1..e(r): {bad_range}; layer size not 2*3^(j-1): "
    f"{bad_size}; T not onto layer j-1 three to one, or side changed: {bad_map}; x -> -x not a side swap in the "
    f"layer: {bad_neg}")

# order cross-check of the orbit definition on r < 600
exc = 0
for r in primerange(5, 600):
    e = v3(r * r - 1)
    for x in range(r):
        o = order(x, r)
        L = layer_of(x, r, e)
        if o is None:
            want = None
        else:
            oo, s = o, "N'"
            if oo % 2 == 0:
                oo //= 2
                s = "N"
            j = v3(oo)
            want = (j, s) if oo == 3 ** j and j >= 1 else None
        if want != L:
            exc += 1
say(f"A: orbit definition of the layers against the order definition (K58), r < 600, all classes: exceptions {exc}")

# depth bound and gate column law, from the classes: every class of layer j at r needs 3^j | r -+ 1
exc = 0
for r in primes:
    e = v3(r * r - 1)
    rs = r if r % 6 == 1 else -r
    kp = -(rs - 1) // 6
    for j in range(2, e + 1):
        if not ((r - 1) % 3 ** j == 0 or (r + 1) % 3 ** j == 0) or kp % 3 ** (j - 1) != 0:
            exc += 1
say(f"A: gate column law (a gate at level k = j - 1 has 3^(k+1) | r -+ 1 and 3^k | k_r), r < 3000: exceptions {exc}")

# ---- B / F2: twin pairs m < 500
pairs = [m for m in range(1, 500) if isprime(6 * m - 1) and isprime(6 * m + 1)]
exc = tor = 0
for m in pairs:
    lo, up = 6 * m - 1, 6 * m + 1
    if v3(lo * lo - 1) != 1 + v3(m) or v3(up * up - 1) != 1 + v3(m):
        exc += 1
    if not ((lo + 1) % 3 == 0 and (up - 1) % 3 == 0):
        tor += 1
say(f"B: twin pairs m < 500: {len(pairs)}; e(6m-1) = e(6m+1) = 1 + v3(m) fails: {exc}; 3-part not in the torus "
    f"(lower) and Z/r* (upper): {tor}; pairs with 3 | m: {sum(1 for m in pairs if m % 3 == 0)}")


# ---- C1: the pair form, any m (6m -+ 1 prime or not), q = 6m - 1 and 6m + 1 themselves
def Hmod(k, a, b, q):
    h = a % q
    for i in range(k):
        h = (h ** 3 - 3 * h * pow(b * b, 3 ** i, q)) % q
    return h


exc = cnt = 0
for n in range(-60, 301):
    X = 6 * n
    for m in range(1, 401):
        for k in range(0, 4):
            for q, sgn in ((6 * m - 1, 1), (6 * m + 1, -1)):
                t = X % q
                for _ in range(k):
                    t = (t ** 3 - 3 * t) % q
                F = (Hmod(k, n, m, q) - pow(m, 3 ** k, q)) % q
                G = (Hmod(k, n, m, q) + pow(m, 3 ** k, q)) % q
                Nk, Npk = (t - 1) % q == 0, (t + 1) % q == 0
                cnt += 1
                if sgn == 1:
                    exc += (Nk != (F == 0)) + (Npk != (G == 0))
                else:
                    exc += (Npk != (F == 0)) + (Nk != (G == 0))
say(f"C1: pair form on -60 <= n <= 300, 1 <= m <= 400 (6m -+ 1 prime or not), k = 0..3: {cnt} cases; exceptions "
    f"{exc}")

# ---- C3: triangle and the Moebius map on layer 2
exc = 0
for n in range(-30, 31):
    for m in range(-30, 31):
        F1 = n ** 3 - 3 * n * m * m - m ** 3
        G1 = lambda a, b: a ** 3 - 3 * a * b * b + b ** 3
        if not (F1 == G1(m, n + m) == -G1(n + m, n)):
            exc += 1
say(f"C3: F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n) on |n|, |m| <= 30: exceptions {exc}")
orbN = orbNp = tot = keep3 = tot3 = 0
for r in primes:
    e = v3(r * r - 1)
    if e < 2:
        continue
    tot += 1
    lay = {x: layer_of(x, r, e) for x in range(r)}
    sN = sorted(x for x in range(r) if lay[x] == (2, "N"))
    sNp = sorted(x for x in range(r) if lay[x] == (2, "N'"))
    M = lambda y: (-pow(1 + y, -1, r)) % r
    Mp = lambda y: pow(1 - y, -1, r) % r
    x0 = sN[0]
    if sorted({x0, M(x0), M(M(x0))}) == sN and M(M(M(x0))) == x0 and M(x0) != x0:
        orbN += 1
    x0 = sNp[0]
    if sorted({x0, Mp(x0), Mp(Mp(x0))}) == sNp and Mp(Mp(Mp(x0))) == x0 and Mp(x0) != x0:
        orbNp += 1
    if e >= 3:
        tot3 += 1
        l3 = [x for x in range(r) if lay[x] and lay[x][0] == 3]
        if all((1 + x) % r and lay[M(x)] and lay[M(x)][0] == 3 for x in l3):
            keep3 += 1
say(f"C3: primes r < 3000 with 9 | r^2 - 1: {tot}; layer-2 side-N classes one 3-cycle of y -> -1/(1+y): {orbN}; "
    f"side-N' classes one 3-cycle of y -> 1/(1-y): {orbNp}")
say(f"C3: primes with 27 | r^2 - 1: {tot3}; of them where y -> -1/(1+y) keeps layer 3: {keep3}")

# ---- C4: twin pairs holding twin bases
twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
B = 200000
tp = [m for m in range(1, B // 6) if 6 * m + 1 < B and isprime(6 * m - 1) and isprime(6 * m + 1)]
tp3 = [m for m in tp if m % 3 == 0]


def hold(n, r):
    """(level k, side) if r divides N_k(6n) or N'_k(6n) for some k >= 0, else None (one Lucas value + order)."""
    a = 6 * n
    eps = jacobi_symbol((a * a - 4) % r, r)
    if eps == 0:
        return None
    J = v3(r - eps)
    if J < 1 or lucV(a, 2 * 3 ** J, r) != 2:
        return None
    o = order(a, r)
    s = "N"
    if o % 2 == 0:
        o //= 2
    else:
        s = "N'"
    j = v3(o)
    if o != 3 ** j or j < 1:
        return None
    return (j - 1, s)


one = Counter()
both = []
bases_one = set()
bases_one_hi = set()
for n in twins:
    for m in tp3:
        if m <= n:
            continue
        hl, hu = hold(n, 6 * m - 1), hold(n, 6 * m + 1)
        if hl:
            one[("lower",) + hl] += 1
            bases_one.add(n)
        if hu:
            one[("upper",) + hu] += 1
            bases_one.add(n)
        if hl and hu:
            both.append((n, m, hl, hu))
say(f"C4: twin bases n <= 3000: {len(twins)}; twin pairs m (both members prime, 6m + 1 < {B}): {len(tp)}, with "
    f"3 | m: {len(tp3)}")
say(f"C4: one-leg holds by (member, level, side): {dict(sorted(one.items()))}")
say(f"C4: bases with a one-leg hold by a twin pair m > n: {len(bases_one)}")
say(f"C4: both-leg holds (both members of one pair hold the same base): {len(both)}")
for t in both[:20]:
    say(f"   base {t[0]} pair m = {t[1]} ({6 * t[1] - 1}, {6 * t[1] + 1}): lower level {t[2][0]} side {t[2][1]}, "
        f"upper level {t[3][0]} side {t[3][1]}")
say(f"C4: both-leg holds by (lower, upper): {dict(Counter((t[2], t[3]) for t in both))}")
same = [t for t in both if t[2][0] == t[3][0] and t[2][1] != t[3][1]]
say(f"C4: both-leg holds at one level on opposite sides (36m^2 - 1 divides F_k or G_k): {len(same)}")
for t in same[:10]:
    n, m, k = t[0], t[1], t[2][0]
    h = n
    for i in range(k):
        h = h ** 3 - 3 * h * (m * m) ** (3 ** i)
    Fk, Gk = h - m ** (3 ** k), h + m ** (3 ** k)
    say(f"   base {n} pair {m} level {k}: (36m^2 - 1) | F_k: {Fk % (36 * m * m - 1) == 0}, | G_k: "
        f"{Gk % (36 * m * m - 1) == 0}")
# any twin pair at all (not only m > n): both-leg holds with m < n
both_lo = []
for n in twins:
    for m in tp3:
        if m >= n:
            break
        hl, hu = hold(n, 6 * m - 1), hold(n, 6 * m + 1)
        if hl and hu:
            both_lo.append((n, m, hl, hu))
say(f"C4: both-leg holds with the pair below the base (m < n): {len(both_lo)}; first: {both_lo[:5]}")

with open("session98_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
