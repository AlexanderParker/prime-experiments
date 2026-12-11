"""Session 91: walk from the 60-digit row of N' at column 87, level 3, by trial division of r* - 2 to a stated bound."""
from sympy import isprime, factorint, primerange

B = 10 ** 7
T = lambda x: x ** 3 - 3 * x
X3 = T(T(T(522)))
q = X3 + 1
for d in (5669, 65609, 107243):
    q //= d
assert isprime(q)
star = lambda p: p if p % 6 == 1 else -p
small = list(primerange(5, B))


def split(v):
    v = abs(v)
    f = []
    for p in small:
        if p * p > v:
            break
        while v % p == 0:
            f.append(p)
            v //= p
    return sorted(set(f)), v


def show(r, depth, L=521):
    v = star(r) - 2
    f, rest = split(v)
    tag = "prime" if rest > 1 and isprime(rest) else ("1" if rest == 1 else f"composite, {len(str(rest))} digits")
    print("  " * depth + f"row {r if r < 10**12 else str(len(str(r))) + '-digit'} (r = {r % 6} mod 6): arrows below {B}: {f}; rest {tag}")
    return f, rest


f, rest = show(q, 0)
for p in f:
    e = factorint(abs(star(p) - 2))
    print(f"    arrow {p}: rows of p* - 2 {sorted(e)}")
if rest > 1 and isprime(rest):
    f2, rest2 = show(rest, 1)
