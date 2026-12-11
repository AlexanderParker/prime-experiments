"""Session 109, P2: the converse of square_block for the family r = 2 (pairs 4 * 3^b -+ 1).

For each twin base n <= 10^5 with 3n + 1 not a square: does some b >= 2 satisfy C+(n, b) or C-(n, b)?
  C+: (R | q+) = 1 and (L | q+) = 1, q+ = 4 * 3^b + 1;  C-: (R | q-) = 1 and (L | q-) = -1, q- = 4 * 3^b - 1.
Read with the reduced form (Jacobi reciprocity; checked against the direct symbol in session 108): depends on b only
through 3^b modulo the odd parts of 3n -+ 1. Period P(n) = lcm of the orders of 3 modulo them. Scan b = 2..min(P+1, 4000)."""
from math import isqrt, lcm
from sympy import isprime, jacobi_symbol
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
    cp = jac_reduced(R, b, 1) == 1 and jac_reduced(L, b, 1) == 1
    cm = jac_reduced(R, b, -1) == 1 and jac_reduced(L, b, -1) == -1
    return cp or cm


CAP = 4000
bases = [n for n in range(1, 10 ** 5 + 1) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 10^5: {len(bases)}")
squares = [n for n in bases if isqrt(3 * n + 1) ** 2 == 3 * n + 1]
say(f"bases with 3n + 1 a square: {len(squares)}: {squares}")
exc = []
undecided = []
full = 0
least = {}
for n in bases:
    if n in squares:
        continue
    _, mp = split2(3 * n + 1)
    _, mm = split2(3 * n - 1)
    P = lcm(n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
    top = min(P + 1, CAP)
    found = None
    for b in range(2, top + 1):
        if good(n, b):
            found = b
            break
    if found is None:
        if P + 1 <= CAP:
            exc.append((n, P))
        else:
            undecided.append((n, P))
    else:
        least[found] = least.get(found, 0) + 1
    if P + 1 <= CAP:
        full += 1
say(f"non-square bases: {len(bases) - len(squares)}; period scanned in full: {full}")
say(f"P2 exceptions (period scanned in full, no good b): {len(exc)} {exc[:30]}")
say(f"P2 undecided (P > {CAP}, no good b up to {CAP}): {len(undecided)} {undecided[:30]}")
say(f"least good b, distribution: {dict(sorted(least.items())[:20])}")
for n in squares:
    assert not any(good(n, b) for b in range(2, 200)), n
say("square bases: no good b in 2..199 at every one (square_block)")
with open("session109_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
