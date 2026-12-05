"""Session 46, T1: bitwise patterns on the binary digits of the members of the twin stretches of rungs 5..13.

The bit string of N is the polynomial beta(N) over F_2 (an int used as a bit mask); f_N is the same string over Z.
"""
import math

from sympy import Poly, discriminant, symbols

X = symbols("X")
RUNGS = [(5, 7), (7, 11), (11, 13), (13, 17)]


def isprime(n):
    return n >= 2 and all(n % f for f in range(2, math.isqrt(n) + 1))


def prime_factors(n):
    out, f = [], 2
    while f * f <= n:
        while n % f == 0:
            out.append(f)
            n //= f
        f += 1
    if n > 1:
        out.append(n)
    return out


def pc(n):
    return bin(n).count("1")


def bits(n):
    return [(n >> j) & 1 for j in range(n.bit_length())]


# ---- F_2[X] on bit masks
def clmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def pmod(a, b):
    db = b.bit_length()
    while a.bit_length() >= db:
        a ^= b << (a.bit_length() - db)
    return a


def pdiv(a, b):
    q, db = 0, b.bit_length()
    while a.bit_length() >= db:
        s = a.bit_length() - db
        q |= 1 << s
        a ^= b << s
    return q


def pgcd(a, b):
    while b:
        a, b = b, pmod(a, b)
    return a


def pderiv(a):
    r, j = 0, 1
    while (a >> j):
        if (a >> j) & 1 and j % 2 == 1:
            r |= 1 << (j - 1)
        j += 1
    return r


def pfactor(a):
    """Irreducible factors of a over F_2, with multiplicity, as bit masks."""
    out, d = [], 2
    while a.bit_length() > 1:
        if d.bit_length() - 1 > (a.bit_length() - 1) // 2:
            out.append(a)
            break
        if pmod(a, d) == 0:
            out.append(d)
            a = pdiv(a, d)
        else:
            d += 1
    return out


def pirr(a):
    return len(pfactor(a)) == 1


def pstr(a):
    t = [("X^%d" % j if j > 1 else ("X" if j == 1 else "1")) for j in range(a.bit_length() - 1, -1, -1) if (a >> j) & 1]
    return " + ".join(t) if t else "0"


# ---- carries of M * K in base 2
def carries(M, K):
    bm, bk = bits(M), bits(K)
    a = [0] * (len(bm) + len(bk) + 2)
    for i, x in enumerate(bm):
        if x:
            for j, y in enumerate(bk):
                if y:
                    a[i + j] += 1
    c, d, cin = [], [], 0
    for j in range(len(a)):
        t = a[j] + cin
        d.append(t & 1)
        cin = t >> 1
        c.append(cin)
    assert cin == 0
    return a, d, c


# ---- the objects
members = [n for n in range(25, 289) if n % 6 in (1, 5)]
rung_of = {}
for g, g2 in RUNGS:
    for n in members:
        if g * g <= n < g2 * g2:
            rung_of[n] = g
frame_open = [n for n in members if all(n % p for p in (5, 7, 11) if p < rung_of[n])]
primes = [n for n in frame_open if isprime(n)]
strikes = [n for n in frame_open if not isprime(n)]
cols = [k for k in range(5, 48) if (6 * k - 1) in rung_of and (6 * k + 1) in rung_of
        and rung_of[6 * k - 1] == rung_of[6 * k + 1]]
print(f"members {len(members)}; frame-open {len(frame_open)}: primes {len(primes)}, strikes {len(strikes)} {strikes}")
print(f"interior columns {len(cols)}: {cols[0]}..{cols[-1]} without {sorted(set(range(5, 48)) - set(cols))}")
assert all(n == rung_of[n] * (n // rung_of[n]) and isprime(n // rung_of[n]) for n in strikes)

# ---- (a) the laws
bad_ci = bad_cs = n_split = 0
for n in members:
    if isprime(n):
        continue
    for M in sorted(set(prime_factors(n))):
        K = n // M
        a, d, c = carries(M, K)
        n_split += 1
        lhs = [a[j] - (d[j] if j < len(d) else 0) for j in range(len(a))]
        rhs = [2 * c[j] - (c[j - 1] if j else 0) for j in range(len(a))]
        cbar = sum((c[j] & 1) << j for j in range(len(c)))
        ok = (lhs == rhs and sum(d[j] << j for j in range(len(d))) == n and pc(M) * pc(K) == pc(n) + sum(c)
              and clmul(M, K) ^ n == cbar << 1 and (sum(c) == 0) == (cbar == 0) == (max(a) <= 1))
        bad_ci += not ok
        bad_cs += (pmod(n, M) == 0) != (pmod(cbar, M) == 0)
bad_xc = bad_x1 = 0
for k in cols:
    v = (k & -k).bit_length() - 1
    lo, up = 6 * k - 1, 6 * k + 1
    bad_xc += not (lo ^ up == 2 ** (v + 2) - 2 and pc(up) - pc(lo) == 1 - v)
for n in members:
    bad_x1 += (pmod(n, 3) == 0) != (pc(n) % 2 == 0)
bad_sw = n_sw = 0
for n in members:
    if pgcd(n, pderiv(n)) != 1:
        continue
    n_sw += 1
    r, deg = len(pfactor(n)), n.bit_length() - 1
    disc = int(discriminant(Poly(sum(b * X ** j for j, b in enumerate(bits(n))), X)))
    assert disc % 8 in (1, 5)
    bad_sw += ((r - deg) % 2 == 0) != (disc % 8 == 1)
print(f"(a) CI: {n_split} splits, exceptions {bad_ci}; CS exceptions {bad_cs}; XC exceptions {bad_xc} on {len(cols)} "
      f"columns; X1 exceptions {bad_x1} on {len(members)} members; SW: {n_sw} squarefree members, exceptions {bad_sw}")

# ---- (b) the strikes of row g in its stretch
print("(b) strikes N = g m: carries, carry-less strikes, factors of beta(N) over F_2")
free = []
for n in strikes:
    g = rung_of[n]
    m = n // g
    a, d, c = carries(g, m)
    cbar = sum((c[j] & 1) << j for j in range(len(c)))
    if sum(c) == 0:
        free.append(n)
    print(f"  {n} = {g} x {m}: bits {n:b}, pc {pc(n)} = {pc(g)} x {pc(m)} - {sum(c)}; c = {pstr(sum(1 << j for j in range(len(c)) if c[j]))}"
          f"{' (some c_j > 1)' if max(c) > 1 else ''}; beta({g}) | beta(N): {pmod(n, g) == 0}; "
          f"beta({m}) | beta(N): {pmod(n, m) == 0}; beta(N) factors {pfactor(n)}")
print(f"  carry-free strikes: {free}")

# ---- (c) columns
cl_irr = [n for n in members if pirr(n)]
print(f"(c) members with beta irreducible over F_2 ({len(cl_irr)}): {cl_irr}")
cl_twin = [k for k in cols if pirr(6 * k - 1) and pirr(6 * k + 1)]
tw = [k for k in cols if isprime(6 * k - 1) and isprime(6 * k + 1)]
print(f"  carry-less twin columns: {cl_twin}, v_2(k) = {[(k & -k).bit_length() - 1 for k in cl_twin]}")
print(f"  twin columns ({len(tw)}): {tw}; common {sorted(set(tw) & set(cl_twin))}")
for k in cl_twin:
    print(f"    k = {k}: ({6 * k - 1}, {6 * k + 1}) = ({prime_factors(6 * k - 1)}, {prime_factors(6 * k + 1)})")
one = [k for k in cols if ((k & -k).bit_length() - 1) % 2 == 0]
print(f"  columns with v_2(k) even: {len(one)}; exactly one member struck by X + 1 at "
      f"{sum((pc(6 * k - 1) % 2 == 0) != (pc(6 * k + 1) % 2 == 0) for k in one)} of them")

# ---- (d) the readings on the frame-open members
readings = {
    "popcount parity (1 = odd)": lambda n: pc(n) % 2,
    "beta irreducible over F_2": lambda n: int(pirr(n)),
    "F_2 factor parity (-1)^r": lambda n: (-1) ** len(pfactor(n)),
}
print("(d) readings on the frame-open members (52 primes, 11 strikes)")
for name, f in readings.items():
    vp, vs = {}, {}
    for n in primes:
        vp.setdefault(f(n), []).append(n)
    for n in strikes:
        vs.setdefault(f(n), []).append(n)
    print(f"  {name}:")
    for val in sorted(set(vp) | set(vs)):
        print(f"    value {val}: primes {len(vp.get(val, []))} (first {vp.get(val, [None])[0]}), "
              f"strikes {len(vs.get(val, []))} {vs.get(val, [])}")
    print(f"    separates primes from strikes: {not (set(vp) & set(vs))}")
agree = [n for n in frame_open if (-1) ** len(pfactor(n)) == (-1) ** len(prime_factors(n))]
print(f"  F_2 factor parity = lambda at {len(agree)} of {len(frame_open)} frame-open members "
      f"(primes {sum(isprime(n) for n in agree)} of {len(primes)}, strikes {sum(not isprime(n) for n in agree)} of {len(strikes)})")
for n in (25, 29, 31, 77):
    print(f"  {n}: bits {n:b}, pc {pc(n)}, beta factors {[pstr(x) for x in pfactor(n)]}")
