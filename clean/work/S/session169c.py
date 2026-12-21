# Session 169, script c: goal test of the next statement, the congruence part of the two-unit equation,
# at the members of the six open own-level columns of S168 section 8.5 (L = 2, 3, 4).
# For each member m: one root r of T^L(x) + 1 mod m (found by brute force in chunks), the cyclotomic units
# xi_a = U_(a-1)(r), 1 < a < 3^(L+1)/2, 3 not | a, and -1; the index of their image in F_m*.
# Index 1 means: the congruence part of u pi + u' rho = 2 is solvable at that member for every prime pair.
# Run: uv run --no-project --with sympy --with numpy python session169c.py > session169c_out.txt
import numpy as np
from sympy import factorint

COLS = [(2, 2970), (2, 128520), (3, 1259388), (3, 3776868), (4, 12991752), (4, 1592622)]


def tl(z, m, L):
    for _ in range(L):
        z = ((z * z) % m * z - 3 * z) % m
    return z


def one_root(m, L):
    count = 0
    first = None
    step = 1 << 21
    for s in range(0, m, step):
        x = np.arange(s, min(m, s + step), dtype=np.int64)
        z = tl(x.copy(), m, L)
        hit = np.nonzero(z == m - 1)[0]
        if hit.size and first is None:
            first = int(x[hit[0]])
        count += int(hit.size)
    return first, count


def cheb_U(n, r, m):
    if n == 0:
        return 1
    u0, u1 = 1, r % m
    for _ in range(n - 1):
        u0, u1 = u1, (r * u1 - u0) % m
    return u1


def index_of(gens, m):
    f = factorint(m - 1)
    idx = 1
    detail = []
    for l, e in f.items():
        kmin = e
        for g in gens:
            kk = 0
            while kk < e and pow(g, (m - 1) // l ** (kk + 1), m) == 1:
                kk += 1
            kmin = min(kmin, kk)
            if kmin == 0:
                break
        if kmin:
            idx *= l ** kmin
            detail.append(f"{l}^{kmin}")
    return idx, detail, f


print("Unit index at the members of the six open own-level columns (S168 section 8.5)")
print(f"{'L':>2} {'6y':>10} {'member':>10} {'roots':>6} {'r':>10} {'#units':>6} {'index':>6}  factorization of m - 1")
for L, c in COLS:
    M = 3 ** (L + 1)
    avals = [a for a in range(2, (M - 1) // 2 + 1) if a % 3]
    for m in (c - 1, c + 1):
        r, cnt = one_root(m, L)
        gens = [m - 1] + [cheb_U(a - 1, r, m) for a in avals]
        idx, det, f = index_of(gens, m)
        fs = " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))
        print(f"{L:>2} {c:>10} {m:>10} {cnt:>6} {r:>10} {len(gens):>6} {idx:>6}  {fs}" + (f"  (missing {'*'.join(det)})" if det else ""))
