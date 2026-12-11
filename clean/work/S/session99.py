"""Session 99 checks: the transfer law C_a (Chebyshev map) at every level, the bare converse, the tree of a prime as one
orbit of a spine, and whether the holds of twin pairs on twin bases fall on the columns the maps tie to the base."""
from collections import Counter
import sympy as sp
from sympy import factorint, isprime, jacobi_symbol, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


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


def C_int(x, a):
    v0, v1 = 2, x
    for _ in range(a):
        v0, v1 = v1, x * v1 - v0
    return v0


def T(x):
    return x ** 3 - 3 * x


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


def level_row(a, r):
    """(k, side) if r divides T^k(a) - 1 (N) or T^k(a) + 1 (N'), k >= 0, else None (K58 order law)."""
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


# ---- G1 / A1-A3 symbolic
x = sp.symbols("x")


def Cpoly(a):
    v0, v1 = sp.Integer(2), x
    for _ in range(a):
        v0, v1 = v1, sp.expand(x * v1 - v0)
    return v0


Tp = x ** 3 - 3 * x
bad = 0
for a in (1, 5, 7, 11, 13):
    Ca = Cpoly(a)
    if sp.expand(Ca.subs(x, Tp) - Tp.subs(x, Ca)) != 0:
        bad += 1
    if Ca.subs(x, 1) != 1 or Ca.subs(x, -1) != -1:
        bad += 1
    for b in (2, 3, 4, 6):
        if sp.expand(Cpoly(a * b) - Ca.subs(x, Cpoly(b))) != 0:
            bad += 1
    Tk = x
    for k in (1, 2):
        Tk = sp.expand(Tk.subs(x, Tp))
        TkC = sp.expand(Tk.subs(x, Ca))
        if sp.rem(TkC - 1, Tk - 1, x) != 0 or sp.rem(TkC + 1, Tk + 1, x) != 0:
            bad += 1
    if any(C_int(6 * n, a) % 6 for n in range(1, 40)):
        bad += 1
say(f"A1-A3: a in (1, 5, 7, 11, 13): C_a T = T C_a, C_a(+-1) = +-1, C_a C_b = C_ab (b = 2, 3, 4, 6), "
    f"T^k x -+ 1 | T^k(C_a x) -+ 1 (k = 1, 2), 6 | C_a(6n) (n < 40): mismatches {bad}")

# ---- A3 numerically: transfer of level rows, and A4 the bare converse
fwd_exc = conv_cnt = 0
first = None
for n in range(1, 41):
    for q in primerange(5, 400):
        for a in (5, 7, 11, 13):
            Ln = level_row(6 * n, q)
            La = level_row(lucV(6 * n, a, q), q)
            if Ln is not None and La != Ln:
                fwd_exc += 1
            if La is not None and Ln is None and La[0] >= 1:
                conv_cnt += 1
                if first is None:
                    first = (n, q, a, order(6 * n, q), La)
say(f"A3: n <= 40, q < 400, a in (5, 7, 11, 13): a level row of n that is not the same level row of n_a: {fwd_exc}")
say(f"A4: bare converse at gate level >= 1 (q a gate of n_a, not a level row of n): {conv_cnt} instances; first (n, q, a, ord u_n, row of n_a):"
    f" {first}")

# ---- B / G2: the tree as one orbit of a spine
tot = bad_orbit = bad_perm = 0
for r in primerange(5, 1500):
    e = v3(r * r - 1)
    if e < 2:
        continue
    tot += 1
    lay = {}
    for c in range(r):
        L = level_row(c, r)
        if L is not None and L[0] >= 1:
            lay[c] = (L[0] + 1, L[1])
    spine = next(c for c, v in lay.items() if v == (e, "N"))
    N = 2 * 3 ** e
    orb = {lucV(spine, b, r) for b in range(1, N) if v3(b) <= e - 2}
    if orb != set(lay):
        bad_orbit += 1
    for b in range(1, N):
        if b % 2 and b % 3:
            if any(lay.get(lucV(c, b, r)) != v for c, v in lay.items()):
                bad_perm += 1
                break
    # layer shift: C_b moves layer by v3(b) and side N -> N' iff b even
    for b in range(1, N):
        i = v3(b)
        if i > e - 2:
            continue
        img = lucV(spine, b, r)
        want = (e - i, "N" if b % 2 else "N'")
        if lay.get(img) != want:
            bad_orbit += 1
            break
say(f"B: primes 5 <= r < 1500 with e >= 2: {tot}; gate classes not the orbit of one spine (or layer shift wrong): "
    f"{bad_orbit}; C_b (gcd(b, 6) = 1) not a permutation of each layer, side kept: {bad_perm}")

# ---- C: holds on tied columns, and holds as splits of the level pair's column
twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
B = 200000
tp = [m for m in range(1, B // 6) if 6 * m + 1 < B and isprime(6 * m - 1) and isprime(6 * m + 1)]
tp3 = [m for m in tp if m % 3 == 0]
MMAX = tp[-1]


def cplus(a, b):
    return a + b - 6 * a * b


holds = []
both_any = both_c1 = 0
for n in twins:
    for m in tp3:
        hl, hu = level_row(6 * n, 6 * m - 1), level_row(6 * n, 6 * m + 1)
        if m > n:
            if hl:
                holds.append((n, m, 6 * m - 1, hl))
            if hu:
                holds.append((n, m, 6 * m + 1, hu))
        elif m < n and hl and hu:
            both_any += 1
            both_c1 += hl[0] == hu[0] and hl[1] != hu[1]
say(f"C: one-leg holds above the base: {len(holds)}; both-leg holds below the base: any form {both_any}, C1 form "
    f"(same level, opposite sides) {both_c1}")

on_tied = []
split_exc = 0
for (n, m, p, (k, side)) in holds:
    ms = [n]
    while ms[-1] <= 10 ** 6 and len(ms) < 12:
        ms.append(T(6 * ms[-1]) // 6)
    tied = set(ms[1:])
    tied |= {ms[i - 1] + ms[i] for i in range(1, len(ms))}
    for a in (5, 7, 11, 13):
        for mk in ms[:3]:
            tied.add(C_int(6 * mk, a) // 6)
    if m in tied:
        on_tied.append((n, m, p, k, side))
    # split: the level number of this hold, written as p* times c, c = 1 - 6t
    Tk = 6 * n
    for _ in range(k):
        Tk = T(Tk)
    mk = Tk // 6
    ps = p if p % 6 == 1 else -p
    kp = -(ps - 1) // 6
    if side == "N":
        num = -(Tk - 1)
        col = mk
    else:
        num = Tk + 1
        col = -mk
    if num % ps:
        split_exc += 1
        continue
    c = num // ps
    if (1 - c) % 6:
        split_exc += 1
        continue
    t = (1 - c) // 6
    if cplus(kp, t) != col:
        split_exc += 1
say(f"C2: holds whose pair column is a tied column of the base (m_k, m_(k-1) + m_k, C_a(6 m_k)/6): {len(on_tied)}: "
    f"{on_tied}")
say(f"C3: holds that are not a split of the level pair's column (m_k = cplus(k_p, t) on side N, -m_k on side N'): "
    f"{split_exc} of {len(holds)}")
# the transferred level pairs: members C_a(T_k) -+ 1 are multiples of N_k, N'_k; are they ever twin pairs?
tw = 0
cnt = 0
for n in twins[:60]:
    for a in (5, 7, 11, 13):
        y = C_int(6 * n, a)
        cnt += 1
        if isprime(y - 1) and isprime(y + 1):
            tw += 1
say(f"C1: transferred level-0 pairs C_a(6n) -+ 1 (first 60 twin bases, a in 5, 7, 11, 13): twin pairs {tw} of {cnt} "
    f"(both members are multiples of 6n -+ 1 by A3)")

with open("session99_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
