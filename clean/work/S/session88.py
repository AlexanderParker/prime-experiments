"""Session 88 checks: the turn against one row's replay. Every check compares two sets or two maps."""
from math import gcd
from itertools import product as iproduct


def primes_upto(n):
    s = [True] * (n + 1)
    s[0] = s[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            for k in range(i * i, n + 1, i):
                s[k] = False
    return [i for i in range(n + 1) if s[i]]


PR = primes_upto(5000)
PRSET = set(PR)
ROWS = [p for p in PR if p >= 5]


def star(p):
    return p if p % 6 == 1 else -p


def k_of(u):
    assert (1 - u) % 6 == 0
    return (1 - u) // 6


def x(j):
    return 6 * j - 1


def rows_upto(c):
    return [r for r in ROWS if r <= c]


def openc(c, n):
    return all(n % r != 0 for r in rows_upto(c))


def inv(a, m):
    return pow(a % m, -1, m)


def P_of(c):
    P = 1
    for r in rows_upto(c):
        P *= r
    return P


out = []


def report(name, exc, extra=""):
    out.append(f"{name}: exceptions {exc}{(' ; ' + extra) if extra else ''}")


# C1: N1
exc = 0
pairs = 0
zero = 0
for p in [r for r in ROWS if r <= 199]:
    for r in [r for r in ROWS if r <= 199]:
        if r == p:
            continue
        pairs += 1
        ps, rs = star(p), star(r)
        kp, kr = k_of(ps), k_of(rs)
        lands = (-kp - kr) % rs == 0
        pred = (ps - 2) % r == 0
        if lands != pred:
            exc += 1
        if lands:
            m = (-kp - kr) // rs
            if ps != 2 + rs * x(m):
                exc += 1
            if (m == 0) != (ps + rs == 2):
                exc += 1
            if m == 0:
                zero += 1
report("C1 N1 own column into r's replay", exc, f"ordered pairs {pairs}, m = 0 in {zero}")

# C2: N2
exc = 0
cells = 0
for r in [r for r in ROWS if r <= 73]:
    rs, kr = star(r), k_of(star(r))
    for r2 in [r for r in ROWS if r <= 73]:
        a, h = inv(6, r2), inv(3, r2)
        for m in range(-2 * r * r2, 2 * r * r2):
            partner = -rs * x(m) - 2
            assert partner == x(-(kr + rs * m))
            struck = partner % r2 == 0
            if r2 == r:
                pred = False
            else:
                w = inv(rs, r2)
                pred = (m - (a - h * w)) % r2 == 0
            cells += 1
            if struck != pred:
                exc += 1
report("C2 N2 strike rule on the turn partner", exc, f"cells {cells}")


# C3: cofactor pair pattern = A_tau, tau = 1/v off v, 0 on rows of v
def tau_of(v, c):
    """the class tau mod P_c: 1/v at rows not dividing v, 0 at rows dividing v (CRT)."""
    P = P_of(c)
    t = 0
    for r in rows_upto(c):
        tr = 0 if v % r == 0 else inv(v, r)
        Mr = P // r
        t = (t + tr * Mr * inv(Mr, r)) % P
    return t


def A(t, c, P):
    return {j for j in range(P) if openc(c, x(j)) and openc(c, -x(j) - 2 * t)}


exc = 0
cases = 0
for c in (7, 11, 13):
    P = P_of(c)
    vs = set()
    for r in ROWS:
        if r <= 97:
            vs.add(star(r))
    for r1 in ROWS:
        for r2 in ROWS:
            if r1 < r2 <= 97:
                vs.add(star(r1) * star(r2))
    for v in range(-299, 300):
        if v % 6 == 1:
            vs.add(v)
    for v in sorted(vs):
        tau = tau_of(v, c)
        cof = {m for m in range(P) if openc(c, x(m)) and openc(c, -v * x(m) - 2)}
        At = A(tau, c, P)
        cases += 1
        if cof != At:
            exc += 1
        if all(v % r != 0 for r in rows_upto(c)):
            tooth = {m for m in range(P) if openc(c, v * x(m)) and openc(c, -v * x(m) - 2)}
            if tooth != At:
                exc += 1
            # integer s realising the class: s in range(3P) with P | v(3s+1) - 1
            ss = [s for s in range(-3 * P, 3 * P) if (v * (3 * s + 1) - 1) % P == 0]
            if len({s % P for s in ss}) != 1 or len(ss) != 6:
                exc += 1
report("C3 cofactor pair pattern = A_tau (tau = 1/v off v, 0 on v)", exc, f"cases {cases}")

# C4: tooth 0
exc = 0
for r in [r for r in ROWS if r <= 400]:
    rs = star(r)
    for c in [cc for cc in ROWS if cc < r]:
        P = P_of(c) if c <= 13 else None
        aligned = openc(c, -rs * x(0) - 2)
        pred = all((rs - 2) % rr != 0 for rr in rows_upto(c))
        if aligned != pred:
            exc += 1
    top = openc(r - 1, rs - 2)
    pred = (rs == -r) and ((r + 2) in PRSET)
    if top != pred:
        exc += 1
report("C4 tooth 0: partner open iff no row divides r* - 2; at cut r - 1 iff r lower twin", exc)

# C5: N4
exc = 0
dzero = 0
npairs = 0
for r in [r for r in ROWS if r <= 127]:
    for r2 in [r for r in ROWS if r <= 127]:
        if r2 <= r:
            continue
        npairs += 1
        rs, r2s = star(r), star(r2)
        kr, kr2 = k_of(rs), k_of(r2s)
        D = -(kr + kr2)
        if 6 * D != rs + r2s - 2:
            exc += 1
        for m in range(-15, 16):
            for m2 in range(-15, 16):
                turn = (kr + rs * m) == -(kr2 + r2s * m2)
                nums = rs * x(m) + r2s * x(m2) == -2
                line = rs * m + r2s * m2 == D
                if not (turn == nums == line):
                    exc += 1
        sols = []
        for m in range(-3 * r2, 3 * r2):
            if (-(kr2 + kr + rs * m)) % r2s == 0:
                m2 = -(kr2 + kr + rs * m) // r2s
                if not (rs * x(m) + r2s * x(m2) == -2 and rs * m + r2s * m2 == D):
                    exc += 1
                sols.append((m, m2))
        if len(sols) != 6:
            exc += 1
        sols.sort()
        for (m, m2), (n, n2) in zip(sols, sols[1:]):
            if (n - m, n2 - m2) not in ((r2s, -rs), (-r2s, rs)):
                exc += 1
        if ((0, 0) in sols) != (D == 0):
            exc += 1
        if D == 0:
            dzero += 1
report("C5 N4 link line", exc, f"pairs {npairs}, D = 0 in {dzero}")

# C6: strikes on a linked pair
exc = 0
for r in [r for r in ROWS if r <= 61]:
    for r2 in [r for r in ROWS if r <= 61]:
        if r2 <= r:
            continue
        rs, r2s = star(r), star(r2)
        D = -(k_of(rs) + k_of(r2s))
        m0 = (D * inv(rs, r2)) % r2
        m20 = (D - rs * m0) // r2s
        assert rs * m0 + r2s * m20 == D
        for r3 in [z for z in ROWS if z <= 61]:
            if r3 in (r, r2):
                # own rows: r strikes its tooth always, never the other tooth
                for n in range(3 * r3):
                    m, m2 = m0 + r2s * n, m20 - rs * n
                    X, Y = rs * x(m), r2s * x(m2)
                    if r3 == r and not (X % r == 0 and Y % r != 0):
                        exc += 1
                    if r3 == r2 and not (Y % r2 == 0 and X % r2 != 0):
                        exc += 1
                continue
            cls = set()
            for n in range(r3):
                m, m2 = m0 + r2s * n, m20 - rs * n
                X, Y = rs * x(m), r2s * x(m2)
                if X % r3 == 0 and Y % r3 == 0:
                    exc += 1
                if X % r3 == 0:
                    cls.add(("X", n))
                if Y % r3 == 0:
                    cls.add(("Y", n))
            if len(cls) != 2 or {s for s, _ in cls} != {"X", "Y"}:
                exc += 1
report("C6 strikes on a linked pair", exc)

# C7: CRT halves
exc = 0
for r in [r for r in ROWS if r <= 127]:
    for r2 in [r for r in ROWS if r <= 127]:
        if r2 == r:
            continue
        rs, r2s = star(r), star(r2)
        D = -(k_of(rs) + k_of(r2s))
        for m in range(-2 * r2, 2 * r2):
            if (D - rs * m) % r2s:
                continue
            m2 = (D - rs * m) // r2s
            o, o2 = rs * m, r2s * m2
            if not (o % r == 0 and (o - D) % r2 == 0 and (o2 - D) % r == 0 and o2 % r2 == 0 and o + o2 == D):
                exc += 1
report("C7 linked offsets are the CRT halves of D", exc)

# C8: two-sided carry
exc = 0
c = 11
P = P_of(c)
mults = [13, -11 * -1 * 1, 19, -17, 13 * 19, -17 * 13, -23 * -29, 31, 37 * -41]
mults = sorted({m for m in [13, 19, -17, -23, 31, 37, -41, 13 * 19, -17 * 13, -23 * -29, 31 * 37]})
for u in mults:
    for v in mults:
        if gcd(u, v) != 1:
            continue
        # a must satisfy u | v x(a) + 2
        A_cls = [a for a in range(abs(u)) if (v * x(a) + 2) % u == 0]
        if len(A_cls) != 1:
            exc += 1
            continue
        a0 = A_cls[0]
        fwd = set()
        allc = set()
        for n in range(P):
            a = a0 + abs(u) * n
            b_num = (-2 - v * x(a)) // u
            if (b_num + 1) % 6:
                exc += 1
                continue
            b = (b_num + 1) // 6
            if v * x(a) + u * x(b) != -2:
                exc += 1
            if openc(c, v * x(a)) and openc(c, u * x(b)):
                fwd.add(a % P)
            allc.add(a % P)
        if len(allc) != P:
            exc += 1
        if fwd != A(tau_of(v, c), c, P):
            exc += 1
        # backward side, in b
        bwd = set()
        B_cls = [b for b in range(abs(v)) if (u * x(b) + 2) % v == 0]
        b0 = B_cls[0]
        for n in range(P):
            b = b0 + abs(v) * n
            if openc(c, u * x(b)) and openc(c, -u * x(b) - 2):
                bwd.add(b % P)
        if bwd != A(tau_of(u, c), c, P):
            exc += 1
report("C8 two-sided carry: forward pattern A_(1/v), backward A_(1/u)", exc, f"multipliers {len(mults)}")


# C9: map form across the cut
def split(n, c, q):
    """signed (c, q]-part v = 1 mod 6 and cofactor y with n = v y."""
    v = 1
    y = n
    for r in ROWS:
        if r > q:
            break
        if r <= c:
            continue
        while y % r == 0:
            y //= r
            v *= r
    if v % 6 != 1:
        v, y = -v, -y
    return v, y


exc = 0
c, q = 7, 31
seen = set()
nal = 0
for j in range(-3000, 3001):
    X, Y = x(j), -x(j) - 2
    if not (openc(c, X) and openc(c, Y)):
        continue
    nal += 1
    v, ya = split(X, c, q)
    u, yb = split(Y, c, q)
    if ya % 6 != 5 or yb % 6 != 5:
        exc += 1
        continue
    a, b = (ya + 1) // 6, (yb + 1) // 6
    if not (openc(q, x(a)) and openc(q, x(b)) and v * x(a) + u * x(b) == -2):
        exc += 1
    if gcd(u, v) != 1:
        exc += 1
    jj = k_of(v) + v * a
    if jj != j:
        exc += 1
    key = (v, u, a, b)
    if key in seen:
        exc += 1
    seen.add(key)
# converse: from quadruples
back = 0
for (v, u, a, b) in list(seen):
    j = k_of(v) + v * a
    if not (openc(c, x(j)) and openc(c, -x(j) - 2)) or split(x(j), c, q) != (v, x(a)):
        back += 1
report("C9 map form: alignment at cut 7 <-> two-sided carry over rows (7, 31]", exc + back,
       f"alignments {nal}, quadruples {len(seen)}")

# C10: candidate (a)
c = 5
t = 10
home = openc(c, -x(0) - 2 * t)
inst = (t % 5 == 0) and home
exc = 0
for c in (5, 7, 11, 13):
    P = P_of(c)
    for t in range(-3 * P, 3 * P):
        home = openc(c, x(0)) and openc(c, -x(0) - 2 * t)
        if home != all((2 * t - 1) % r for r in rows_upto(c)):
            exc += 1
        if gcd(t, P) == 1:
            w = inv(t, P)
            if home != all((2 - w) % r for r in rows_upto(c)):
                exc += 1
report("C10 (a) home in A_t iff no row divides 2t - 1; = 2 - 1/t", exc,
       f"manager's wording refuted at c = 5, t = 10: home aligned {inst}")

# C11: inversion by a carry
exc = 0
c = 11
P = P_of(c)
units = [t for t in range(P) if gcd(t, P) == 1]
Acache = {}
for t in range(P):
    pass
for t in units:
    ti = inv(t, P)
    u0 = inv(t * t, P)
    # a multiplier u = 1 mod 6 in the class u0 mod P
    u = next(u for u in range(u0, u0 + 6 * P, P) if u % 6 == 1)
    At = Acache.setdefault(t, A(t, c, P))
    Ai = Acache.setdefault(ti, A(ti, c, P))
    img = {(k_of(u) + u * j) % P for j in At}
    if img != Ai:
        exc += 1
# group order: maps t -> u t^e on units
maps = set()
for uu in units:
    for e in (1, -1):
        maps.add(tuple((uu * pow(t, e, P)) % P for t in units))
report("C11 (b) inversion = carry by t^-2", exc, f"units {len(units)}, group order {len(maps)}")

# C12: tooth 0 on link lines
exc = 0
for r in [r for r in ROWS if r <= 199]:
    for r2 in [r for r in ROWS if r <= 199]:
        if r2 == r:
            continue
        rs, r2s = star(r), star(r2)
        D = -(k_of(rs) + k_of(r2s))
        on = D % r2s == 0
        if on != ((rs - 2) % r2 == 0):
            exc += 1
        if on and r2s * x(D // r2s) != rs - 2:
            exc += 1
report("C12 (c) tooth 0 of r on the link line with r' iff r' | r* - 2", exc)

print("\n".join(out))
