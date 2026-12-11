"""Session 97 checks: the order law of the level rows (u + 1/u = 6n mod q), the Dickson identity, the
classification over all levels, the depth-0 climb in order form, the orders at the ends of the depth >= 1 walks."""
from collections import Counter
from sympy import factorint, isprime, jacobi_symbol, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def star(p):
    return p if p % 6 == 1 else -p


def kcol(m):
    assert (m - 1) % 6 == 0
    return -(m - 1) // 6


def v3(k):
    if k == 0:
        return 99
    e = 0
    while k % 3 == 0:
        k //= 3
        e += 1
    return e


def lucV(a, m, r):
    """V_m mod r for V_0 = 2, V_1 = a, V_(m+2) = a V_(m+1) - V_m (ladder: V_2k = V_k^2 - 2, V_2k+1 = V_k V_k+1 - a)."""
    v0, v1 = 2 % r, a % r
    for bit in bin(m)[2:]:
        if bit == "1":
            v0, v1 = (v0 * v1 - a) % r, (v1 * v1 - 2) % r
        else:
            v0, v1 = (v0 * v0 - 2) % r, (v0 * v1 - a) % r
    return v0


def lucV_int(a, m):
    v0, v1 = 2, a
    for _ in range(m):
        v0, v1 = v1, a * v1 - v0
    return v0


FAC = {}


def order(a, r):
    """Order of u (u + 1/u = a) modulo the prime r, from V_m = 2 iff u^m = 1; None if r | a^2 - 4."""
    D = a * a - 4
    eps = jacobi_symbol(D % r, r)
    if eps == 0:
        return None
    e = r - eps
    if e not in FAC:
        FAC[e] = factorint(e)
    m = e
    assert lucV(a, m, r) == 2 % r
    for f in FAC[e]:
        while m % f == 0 and lucV(a, m // f, r) == 2 % r:
            m //= f
    return m


def three_form(o):
    """(j, side) if o = 2 * 3^j (side N) or 3^j (side N'), else None."""
    s = "N'"
    if o % 2 == 0:
        o //= 2
        s = "N"
    j = 0
    while o % 3 == 0:
        o //= 3
        j += 1
    return (j, s) if o == 1 else None


# ---- 1a: Dickson identity T_k(6n) = V_(3^k), exact integers
exc = 0
for n in range(1, 11):
    y = 6 * n
    for k in range(0, 4):
        if y != lucV_int(6 * n, 3 ** k):
            exc += 1
        y = T(y)
say(f"1a: T_k(6n) = V_(3^k) exactly, n = 1..10, k = 0..3: exceptions {exc}")

# ---- 1d: the order law (the peer's F1, bounded range), and V_m = 2 iff ord | m
trip = excN = excNp = 0
for n in range(1, 41):
    a = 6 * n
    for q in primerange(5, 3000):
        if (36 * n * n - 4) % q == 0:
            continue
        o = order(a, q)
        y = a % q
        for k in range(0, 8):
            trip += 1
            if ((y - 1) % q == 0) != (o == 2 * 3 ** (k + 1)):
                excN += 1
            if ((y + 1) % q == 0) != (o == 3 ** (k + 1)):
                excNp += 1
            y = (y ** 3 - 3 * y) % q
say(f"1d: order law on n = 1..40, 5 <= q < 3000 (q not dividing 36n^2 - 4), k = 0..7: {trip} triples; "
    f"exceptions N {excN}, N' {excNp}")
exc = 0
for n in range(1, 11):
    for q in primerange(5, 400):
        if (36 * n * n - 4) % q == 0:
            continue
        o = order(6 * n, q)
        for m in range(1, 200):
            if (lucV(6 * n, m, q) == 2 % q) != (m % o == 0):
                exc += 1
say(f"1b: V_m = 2 mod q iff ord(u) | m, n = 1..10, q < 400, m < 200: exceptions {exc}")

# ---- 2b: one level, one side (read on the same range)
multi = 0
for n in range(1, 41):
    a = 6 * n
    for q in primerange(5, 3000):
        y, hits = a % q, 0
        for k in range(0, 8):
            hits += ((y - 1) % q == 0) + ((y + 1) % q == 0)
            y = (y ** 3 - 3 * y) % q
        multi += hits > 1
say(f"2b: primes that are level rows twice (two levels or two sides), same range: {multi}")


# ---- 3a: the depth-0 climb in order form
def twin_member(r):
    return isprime(r) and (isprime(r - 2) or isprime(r + 2))


twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
B = 200000
members = [r for r in primerange(7, B) if twin_member(r)]
lvl1_rows = {}
for n in twins:
    x = T(6 * n)
    rows = set()
    for v in (x - 1, x + 1):
        for p in factorint(v):
            if p > 6 * n + 1 and twin_member(p):
                rows.add(p)
    lvl1_rows[n] = rows
passes = {}
for n in twins:
    a = 6 * n
    D = a * a - 4
    got = []
    for r in members:
        if r <= a + 1:
            continue
        eps = jacobi_symbol(D % r, r)
        J = v3(r - eps)
        if J < 2:
            continue
        if lucV(a, 2 * 3 ** J, r) != 2:
            continue
        o = order(a, r)
        jf = three_form(o)
        assert jf is not None and jf[0] >= 2
        got.append((r, jf[0], jf[1]))
    passes[n] = got
with_any = sum(1 for n in twins if passes[n])
with_l1 = sum(1 for n in twins if lvl1_rows[n])
j2_match = all({r for r, j, s in passes[n] if j == 2} == {r for r in lvl1_rows[n] if r < B} for n in twins)
hi = [(n, r, j, s) for n in twins for (r, j, s) in passes[n] if j >= 3]
only_hi = [n for n in twins if passes[n] and not any(j == 2 for _, j, _ in passes[n]) and not lvl1_rows[n]]
say(f"3a: twin bases n <= 3000: {len(twins)}; with a level-1 twin row (any size, from factoring T(6n) -+ 1): "
    f"{with_l1}")
say(f"3a: order-form passes (twin member r, 6n + 1 < r < {B}, ord(u_n mod r) = 3^j or 2*3^j): bases with a pass "
    f"{with_any}; j = 2 passes equal the level-1 twin rows below {B} at every base: {j2_match}")
say(f"3a: passes at j >= 3 (twin rows at level >= 2): {len(hi)}; bases whose only passes are at j >= 3 and which "
    f"have no level-1 twin row: {len(only_hi)}")
for t in hi[:12]:
    say(f"   base {t[0]}: r = {t[1]}, ord = {'2*' if t[3] == 'N' else ''}3^{t[2]}, level {t[2] - 1} side {t[3]}")
no_l1 = [n for n in twins if not lvl1_rows[n]]
say(f"3a: bases with no level-1 twin row: {len(no_l1)}; of them with a pass at j >= 3 below {B}: "
    f"{sum(1 for n in no_l1 if passes[n])}")


# ---- 3b: the depth >= 1 walks to twin ends (session 95/96 enumeration)
AR = {}


def arrows(r):
    if r not in AR:
        AR[r] = sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)
    return AR[r]


def twin_above(r, L):
    return (r % 6 == 5 and isprime(r + 2) and r > L) or (r % 6 == 1 and isprime(r - 2) and r - 2 > L)


def succ(r, L):
    if twin_above(r, L):
        return []
    return [q for q in arrows(r) if q > L]


def all_walks(starts, L, cap=20000):
    res = []
    stack = [[s] for s in starts]
    while stack:
        p = stack.pop()
        r = p[-1]
        if twin_above(r, L):
            res.append(p)
            continue
        for q in succ(r, L):
            if q not in p:
                stack.append(p + [q])
    return res


seen = set()
d0 = dd = 0
start_ok = 0
end_level = []
end_v3 = Counter()
end_3div = 0
starts_seen = 0
cross_n = cross_exc = 0
for n in twins:
    X = 6 * n
    L = X - 1
    x = T(X)
    rN = sorted(p for p in factorint(x - 1) if p > L)
    rNp = sorted(p for p in factorint(x + 1) if p > L)
    for leg, starts in (("N", rN), ("N'", rNp)):
        for pth in all_walks(starts, L):
            for j in range(1, len(pth) + 1):
                pre = tuple(pth[:j])
                if (n, leg, pre) in seen:
                    continue
                seen.add((n, leg, pre))
                if not twin_above(pre[-1], L):
                    continue
                if j == 1:
                    d0 += 1
                    continue
                dd += 1
                p, r = pre[0], pre[-1]
                op = order(X, p)
                starts_seen += 1
                if op == (18 if leg == "N" else 9):
                    start_ok += 1
                if j == 2:
                    num = -(x - 1) if leg == "N" else x + 1
                    c = num // star(p)
                    assert num == star(p) * c and (2 - star(p)) % r == 0
                    t = kcol(c)
                    other_num = x + 1 if leg == "N" else x - 1
                    cross_n += 1
                    cross_exc += (other_num % r == 0) != (t % r == 0)
                o = order(X, r)
                if three_form(o) is not None:
                    other = rNp if leg == "N" else rN
                    same = rN if leg == "N" else rNp
                    end_level.append((n, leg, pre, o, three_form(o), r in other, r in same))
                end_v3[v3(o)] += 1
                end_3div += o % 3 == 0
say(f"3b: landings depth 0 {d0}, depth >= 1 {dd}")
say(f"3b: depth >= 1 start rows with ord(u_n) = 18 (leg N) or 9 (leg N'): {start_ok} of {starts_seen}")
say(f"3b: depth >= 1 twin ends that are level rows (ord = 3^j or 2*3^j): {len(end_level)}")
for t in end_level[:5]:
    say(f"   base {t[0]} leg {t[1]} walk {list(t[2])} end order {t[3]}")
say(f"3b: breakdown (leg, (j, side of the end)): {dict(Counter((t[1], t[4]) for t in end_level))}; ends that are "
    f"level-1 rows of the other leg: {sum(t[5] for t in end_level)}; of the same leg: {sum(t[6] for t in end_level)}")
say(f"3b: cross_arrow on the one-step landings (end r | other level number iff r | t): {cross_n} walks, "
    f"exceptions {cross_exc}")
say(f"3b: walk lengths (rows) of these {len(end_level)} walks: {dict(Counter(len(t[2]) for t in end_level))}")
j2_passes = sum(1 for n in twins for (r, j, s) in passes[n] if j == 2)
say(f"3a: passes at j = 2: {j2_passes}; at j >= 3: {len(hi)}; by j: "
    f"{dict(sorted(Counter(j for n in twins for (r, j, s) in passes[n]).items()))}")
say(f"3c: v3(ord(u_n mod r)) at the {dd} ends: {dict(sorted(end_v3.items()))}; ends with 3 | ord: {end_3div}")

with open("session97_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
