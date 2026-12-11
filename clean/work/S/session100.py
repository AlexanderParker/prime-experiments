"""Session 100 checks: the sign law at every prime level row, the power test above R, the D = 1 pairs, the period of
the sign along the column line, and the two conditions on the twin bases that have no hold in range."""
from collections import Counter
from sympy import factorint, isprime, jacobi_symbol, legendre_symbol, primerange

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


# ---- A3: the sign law at every prime level row (any level, any prime), all bases n <= 200
rows = exc = 0
for n in range(1, 201):
    X = 6 * n
    for q in primerange(5, 5000):
        if (X * X - 4) % q == 0:
            continue
        L = level_row(X, q)
        if L is None:
            continue
        rows += 1
        sq = legendre_symbol((X * X - 4) % q, q) == 1
        if sq != (q % 3 == 1):
            exc += 1
say(f"A3: level rows (any level k >= 0) of bases n <= 200 among primes 5 <= q < 5000: {rows}; "
    f"X^2 - 4 square mod q iff q = 1 mod 3 fails: {exc}")

# ---- A1: the power test above R, on all primes up to 20000 for bases n <= 200
cnt = exc = 0
for n in range(1, 201):
    X = 6 * n
    for q in primerange(X + 3, 10000):
        e = v3(q * q - 1)
        gate = level_row(X, q) is not None
        pw = lucV(X, 2 * 3 ** e, q) == 2
        cnt += 1
        exc += gate != pw
say(f"A1: primes q with X + 2 < q < 10000, bases n <= 200: {cnt} tests; gate iff u^(2*3^e) = 1 fails: {exc}")

# ---- twin bases, twin pairs above R
twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
B = 200000
tp3 = [m for m in range(3, B // 6, 3) if 6 * m + 1 < B and isprime(6 * m - 1) and isprime(6 * m + 1)]
d1 = [m for m in tp3 if m == 3 ** v3(m)]
d1_members = [(m, q) for i in range(1, 12) for m in [3 ** i] for q in (6 * m - 1, 6 * m + 1) if q < B and isprime(q)]
say(f"C2: twin pairs with 3 | M, 6M + 1 < {B}: {len(tp3)}; with D(M) = 1 (M a power of 3): {d1}; prime members "
    f"6 * 3^i -+ 1 below {B}: {d1_members}")

law_exc = 0
tests = 0
pw_without_sign = 0
fail_bases = []
for n in twins:
    X = 6 * n
    a = X * X - 4
    held = False
    sign_pass = pw_pass = members = 0
    for m in tp3:
        if m <= n:
            continue
        e = 1 + v3(m)
        for q, want in ((6 * m - 1, -1), (6 * m + 1, 1)):
            members += 1
            gate = level_row(X, q) is not None
            sgn = legendre_symbol(a % q, q) == want
            pw = lucV(X, 2 * 3 ** e, q) == 2
            tests += 1
            law_exc += gate != pw
            pw_without_sign += pw and not sgn
            sign_pass += sgn
            pw_pass += pw
            held = held or gate
    if not held:
        fail_bases.append((n, members, sign_pass, pw_pass))
say(f"C4: member tests on twin bases (members of twin pairs above R, 3 | M): {tests}; gate iff power test fails: "
    f"{law_exc}; power test passing with the wrong sign: {pw_without_sign}")
say(f"C4: twin bases with no hold in range: {len(fail_bases)}; summed over them: members {sum(f[1] for f in fail_bases)},"
    f" sign passes {sum(f[2] for f in fail_bases)}, power passes {sum(f[3] for f in fail_bases)}")
say(f"   first failing bases (n, members, sign passes, power passes): {fail_bases[:8]}")

# D = 1 members on the twin bases
d1_gate = []
for (m, q) in d1_members:
    want = -1 if q == 6 * m - 1 else 1
    for n in twins:
        X = 6 * n
        if q <= X + 2:
            continue
        g = level_row(X, q) is not None
        s = legendre_symbol((X * X - 4) % q, q) == want
        if g != s:
            d1_gate.append(("exception", n, q))
say(f"A5: D = 1 members against all twin bases below them: sign decides the gate, exceptions "
    f"{sum(1 for t in d1_gate if t[0] == 'exception')}")

# ---- C2: period of the sign along the column line
per_exc = 0
minper = {}
for n in [t for t in twins if 4 * (9 * t * t - 1) < 20000]:
    a = 9 * n * n - 1
    P = 4 * a
    for m in range(1, 20000 - P):
        for s in (-1, 1):
            if jacobi_symbol(a, 6 * m + s) != jacobi_symbol(a, 6 * (m + P) + s):
                per_exc += 1
    for d in sorted(x for x in range(1, P + 1) if P % x == 0):
        if all(jacobi_symbol(a, 6 * m + s) == jacobi_symbol(a, 6 * (m + d) + s)
               for m in range(1, 3 * P) for s in (-1, 1)):
            minper[n] = (d, P)
            break
say(f"C2: sign chi_(6M -+ 1)(9n^2 - 1) periodic in M with period 4(9n^2 - 1) (twin bases with 4(9n^2-1) < 20000): "
    f"exceptions {per_exc}; least period (period, 4(9n^2 - 1)): {minper}")

with open("session100_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
