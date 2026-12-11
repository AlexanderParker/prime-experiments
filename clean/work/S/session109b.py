"""Session 109, B: where can the r = 2 good classes be empty? Scan every n <= 10^6 (twin base or not) with 3n + 1 not
a square: search a good b (C+ or C-, reduced Jacobi form) up to 40; for the rest compute the full period P(n) and scan it
(cap 200000). Report every n with no good class, with the factorizations of 3n + 1 and 3n - 1 and whether n is a twin
base."""
from math import isqrt, lcm
from sympy import isprime, jacobi_symbol, factorint
from sympy.ntheory import n_order

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def split2(m):
    e = 0
    while m % 2 == 0:
        m //= 2
        e += 1
    return e, m


def jac_reduced(x, b, sgn):
    e, m = split2(x)
    q8 = (4 * pow(3, b, 8) + sgn) % 8
    j2 = 1 if q8 in (1, 7) else -1
    val = j2 ** e
    if m > 1:
        qm = (4 * pow(3, b, m) + sgn) % m
        s = -1 if (m % 4 == 3 and q8 % 4 == 3) else 1
        val *= s * jacobi_symbol(qm, m)
    return val


def good(n, b):
    R, L = 6 * n + 2, 6 * n - 2
    if jac_reduced(R, b, 1) == 1 and jac_reduced(L, b, 1) == 1:
        return True
    return jac_reduced(R, b, -1) == 1 and jac_reduced(L, b, -1) == -1


LIM = 10 ** 6
left = []
tested = 0
for n in range(1, LIM + 1):
    if isqrt(3 * n + 1) ** 2 == 3 * n + 1:
        continue
    tested += 1
    if not any(good(n, b) for b in range(2, 41)):
        left.append(n)
say(f"n <= 10^6 with 3n + 1 not a square: {tested}; no good b in 2..40: {len(left)}")
empty, undecided = [], []
for n in left:
    _, mp = split2(3 * n + 1)
    _, mm = split2(3 * n - 1)
    P = lcm(n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
    if P + 1 > 200000:
        if not any(good(n, b) for b in range(41, 200001)):
            undecided.append((n, P))
        continue
    if not any(good(n, b) for b in range(41, P + 2)):
        empty.append(n)
say(f"good classes empty (full period scanned): {len(empty)}; undecided: {len(undecided)} {undecided[:10]}")
for n in empty[:40]:
    tw = isprime(6 * n - 1) and isprime(6 * n + 1)
    say(f"  n={n} twin={tw} 3n+1={factorint(3 * n + 1)} 3n-1={factorint(3 * n - 1)}")
say(f"twin bases among the empty: {[n for n in empty if isprime(6 * n - 1) and isprime(6 * n + 1)]}")
with open("session109b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
