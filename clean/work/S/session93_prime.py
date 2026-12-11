"""Session 93 Part 2 test cases: prime level numbers at column 7 (level 1) and column 87 (level 2)."""
from sympy import factorint, isprime


def T(x):
    return x ** 3 - 3 * x


def star(p):
    return p if p % 6 == 1 else -p


def arrows(r):
    return sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)


def smooth(m, L):
    return all(q <= L for q in factorint(abs(m)))


for n, k in ((7, 1), (87, 2)):
    X = 6 * n
    L = X - 1
    x = X
    for _ in range(k):
        x = T(x)
    N, Np = x - 1, x + 1
    for name, v, w in (("N", N, Np), ("N'", Np, N)):
        if isprime(v):
            rows_w = sorted(factorint(w))
            print(f"column {n} level {k}: {name} = {v} is prime ({len(str(v))} digits); arrows {[a if a < 10**12 else -len(str(a)) for a in arrows(v)]}; "
                  f"partner rows {[a if a < 10**12 else -len(str(a)) for a in rows_w]}; equal {arrows(v) == [r for r in rows_w if r >= 5]}")
            for r in rows_w:
                m = 2 - star(r)
                tw = (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2))
                print(f"   partner row {r if r < 10**12 else str(len(str(r))) + '-digit'}: above L {r > L}, r* = 1 mod 2*3^{k+1}: {(star(r) - 1) % (2 * 3 ** (k + 1)) == 0}, "
                      f"2 - r* L-smooth (in G(L,{k})): {smooth(m, L)}, twin member {tw}, 2 - r* = {dict(factorint(abs(m))) if abs(m) < 10**30 else 'large'}")
