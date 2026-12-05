"""Session 89 checks: the arrow r -> r' iff r' | r* - 2. Every check compares two sets or two maps."""
from itertools import product as iproduct

N = 300_010
spf = list(range(N + 1))
for i in range(2, int(N ** 0.5) + 1):
    if spf[i] == i:
        for k in range(i * i, N + 1, i):
            if spf[k] == k:
                spf[k] = i


def isprime(n):
    n = abs(n)
    return n >= 2 and spf[n] == n


def factor(n):
    n = abs(n)
    f = []
    while n > 1:
        p = spf[n]
        f.append(p)
        n //= p
    return f


def star(p):
    return p if p % 6 == 1 else -p


def k_of(u):
    assert (1 - u) % 6 == 0
    return (1 - u) // 6


def x(j):
    return 6 * j - 1


ROWS = [p for p in range(5, 200_001) if isprime(p)]
ROWSET = set(ROWS)


def arrows(r):
    return sorted(set(factor(star(r) - 2)))


def twin(r):
    return (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2))


out = []


def report(name, exc, extra=""):
    out.append(f"{name}: exceptions {exc}{(' ; ' + extra) if extra else ''}")


# C1
exc = 0
for r in ROWS:
    prod = 1
    for p in factor(star(r) - 2):
        prod *= star(p)
    if prod != 2 - star(r) or -k_of(star(r)) != k_of(2 - star(r)):
        exc += 1
report("C1 2 - r* = product of signed arrow rows; -k_r = k_(2 - r*)", exc, f"rows {len(ROWS)}")

# C2, C3
exc = 0
up = 0
for r in ROWS:
    a = arrows(r)
    if not a:
        exc += 1
    for rp in a:
        if rp > r:
            up += 1
            if not (r % 6 == 5 and rp == r + 2 and a == [r + 2]):
                exc += 1
        else:
            if r % 6 == 1 and rp > r - 2:
                exc += 1
            if r % 6 == 5 and not isprime(r + 2) and 5 * rp > r + 2:
                exc += 1
lower = sum(1 for r in ROWS if r % 6 == 5 and isprime(r + 2))
report("C2 arrows exist, go down except the twin arrow up", exc, f"upward arrows {up}, lower twins {lower}")
exc = 0
for r in ROWS:
    if r % 6 == 5 and isprime(r + 2) and r + 2 <= 200_000:
        if arrows(r) != [r + 2] or arrows(r + 2) != [r]:
            exc += 1
report("C3 twin rows: one arrow each, to each other", exc)

# C4: closure of every row to 20,000 contains a twin pair; twin pairs closed and minimal
exc = 0
for r in [r for r in ROWS if r <= 20_000]:
    seen = {r}
    stack = [r]
    while stack:
        s = stack.pop()
        for t in arrows(s):
            if t not in seen:
                seen.add(t)
                stack.append(t)
    if not any(s % 6 == 5 and s + 2 in seen and isprime(s + 2) for s in seen):
        exc += 1
    if twin(r):
        p = r if r % 6 == 5 else r - 2
        if seen != {p, p + 2}:
            exc += 1
report("C4 every row's closure holds a twin pair; twin pairs closed and minimal", exc)

# C5
exc = 0
tw = 0
for r in ROWS:
    for rp in arrows(r):
        if star(r) + star(rp) == 2:
            tw += 1
            if k_of(star(rp)) != -k_of(star(r)):
                exc += 1
        elif not abs(k_of(star(rp))) < abs(k_of(star(r))):
            exc += 1
report("C5 own columns shrink except on twin arrows", exc, f"twin arrows {tw}")

# C6
exc = 0
na = 0
for r in ROWS[:6000]:
    rs = star(r)
    for rp in arrows(r):
        na += 1
        rps = star(rp)
        w = (2 - rs) // rps
        assert rps * w == 2 - rs
        m = k_of(w)
        if -k_of(rs) != k_of(rps) + rps * m or x(m) != (rs - 2) // rps:
            exc += 1
        others = set(factor(w))
        if (set(arrows(r)) - {rp}) != (others - {rp}) or ((rp in others) != ((rs - 2) % (rp * rp) == 0)):
            exc += 1
        if (m == 0) != (rs + rps == 2):
            exc += 1
report("C6 landing tooth = k_w, cofactor (r* - 2)/r'*, other arrows = rows of w", exc, f"arrows {na}")

# C7
exc = 0
for rp in (5, 7, 11, 13):
    rps = star(rp)
    for m in range(-3000, 3001):
        val = 2 + rps * x(m)
        inT = isprime(val) and abs(val) >= 5
        col = -(k_of(rps) + rps * m)
        own = inT and col == k_of(star(abs(val)))
        if inT != own:
            exc += 1
        for r2 in [z for z in ROWS if z <= 97]:
            struck = val % r2 == 0
            if r2 == rp:
                pred = False
            else:
                pred = (m - (pow(6, -1, r2) - pow(3, -1, r2) * pow(rps, -1, r2))) % r2 == 0
            if struck != pred:
                exc += 1
report("C7 T(r'): tooth in T iff turn partner is an own column; strike classes", exc)

# C8
exc = 0
lists = {}
for S in ((5, 7), (11, 13), (17, 19), (29, 31), (5, 7, 11, 13)):
    direct = sorted(r for r in ROWS if set(arrows(r)) <= set(S))
    vals = set()
    frontier = {1}
    allu = set()
    while frontier:
        new = set()
        for u in frontier:
            for s in S:
                v = u * star(s)
                if abs(2 - v) <= 200_002 * 7 and v not in allu:
                    allu.add(v)
                    new.add(v)
        frontier = {v for v in new if abs(v) <= 400_000}
    for u in allu:
        r = abs(2 - u)
        if r <= 200_000 and isprime(r) and r >= 5:
            if star(r) != 2 - u:
                exc += 1
            vals.add(r)
            for rp in set(factor(u)):
                rest = u // star(rp)
                if -k_of(star(r)) != k_of(star(rp)) + star(rp) * k_of(rest):
                    exc += 1
    if sorted(vals) != direct:
        exc += 1
    lists[S] = [r for r in direct if r not in S]
report("C8 step above S = signed-row values of 2 - u", exc,
       "; ".join(f"{S}: {lists[S][:12]}" for S in lists))

# C9
exc = 0
vals = []
u = 1
for q in [p for p in ROWS if p <= 23]:
    u *= star(q)
    v = 2 - u
    n = abs(v)
    f = []
    d = 5
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 2
    if n > 1:
        f.append(n)
    if any(p <= q for p in f):
        exc += 1
    vals.append((q, v, min(f)))
report("C9 rows of 2 - u above q (u = all rows to q)", exc, str(vals))

# C10
exc = 0
for r in ROWS[:6000]:
    rs = star(r)
    for rp in arrows(r):
        rps = star(rp)
        m = (-k_of(rs) - k_of(rps)) // rps
        D = -(k_of(rs) + k_of(rps))
        if rps * m != D or ((D == 0) != (rs + rps == 2)):
            exc += 1
report("C10 enter offset = D(r, r'), leave at 0", exc)

# C11
exc = 0
for c in (5, 7, 11, 13):
    rows_c = [p for p in ROWS if p <= c]
    for u in range(-2999, 3000):
        if u % 6 != 1:
            continue
        a, b = -u, u - 2
        assert x(k_of(u)) == a and x(-k_of(u)) == b and -k_of(u) == k_of(2 - u)
        al = all(a % p and b % p for p in rows_c)
        pred = all((u * (2 - u)) % p for p in rows_c)
        if al != pred:
            exc += 1
report("C11 (k_u, k_(2-u)) open iff no row divides u(2 - u)", exc)

# C12
ends = {}


def get_ends(r):
    if r in ends:
        return ends[r]
    if twin(r):
        p = r if r % 6 == 5 else r - 2
        ends[r] = frozenset({p})
        return ends[r]
    res = set()
    for t in arrows(r):
        res |= get_ends(t)
    ends[r] = frozenset(res)
    return ends[r]


exc = 0
sq = []
for r in [r for r in ROWS if r <= 20_000]:
    e = get_ends(r)
    if not e:
        exc += 1
    if not twin(r):
        u = set()
        for t in arrows(r):
            u |= get_ends(t)
        if e != u:
            exc += 1
    q2 = int(round((r + 2) ** 0.5))
    if q2 * q2 == r + 2 and isprime(q2):
        sq.append((q2, r))
        if e != get_ends(q2):
            exc += 1
report("C12 ends(r) = union over arrows; q^2 - 2 reaches what q reaches", exc, f"q^2 - 2 rows {sq}")
out.append("examples ends: 97 " + str(sorted(get_ends(97))) + ", 1009 " + str(sorted(get_ends(1009)))
           + ", 53 " + str(sorted(get_ends(53))))
print("\n".join(out))
