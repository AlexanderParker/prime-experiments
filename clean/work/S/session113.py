"""Session 113: the level legs T^k(6n) -+ 1 of the 55 twin bases n <= 300, read through the teeth of their gears.

Minus leg L_k^- = T^k(6n) - 1, plus leg L_k^+ = T^k(6n) + 1. A gear q of level k has q = eps mod 3^(k+1), eps = +-1.
Checks: admissibility of every prime factor found, the half (AB | q) = eps, the side law, pairwise coprimality of all
legs of levels 0..5, tooth counts and nesting for gears q < 3000 at levels 0..4, Lucas images V_j(6n), twin levels
1..5, and the smallest gear of every composite leg at levels 1, 2."""
from math import gcd
from sympy import isprime, jacobi_symbol, factorint, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def lucV(P, m):
    a, b = 2, P
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = a * b - P, b * b - 2
        else:
            a, b = a * a - 2, a * b - P
    return a


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
PR = list(primerange(5, 10 ** 6))
say(f"bases: {len(bases)}")

# P2: factors at levels 1..3
adm_exc = half_exc = side_exc = 0
nfac = {1: [], 2: [], 3: []}
smallest = []
side_rows = 0
for n in bases:
    X = 6 * n
    AB = 9 * n * n - 1
    R = X + 2
    y = X
    for k in (1, 2, 3):
        y = T(y)
        M = 3 ** (k + 1)
        for s, leg in ((-1, y - 1), (1, y + 1)):
            if k == 1:
                fs = sorted(factorint(leg).keys())
            else:
                fs = [q for q in PR if leg % q == 0]
            nfac[k].append(len(fs))
            for q in fs:
                if q % M == 1:
                    eps = 1
                elif q % M == M - 1:
                    eps = -1
                else:
                    adm_exc += 1
                    continue
                if jacobi_symbol(AB, q) != eps:
                    half_exc += 1
                rq = jacobi_symbol(R, q)
                side_rows += 1
                if (q - eps) % 4 == 2:
                    if (rq == 1) != (s == -1):
                        side_exc += 1
                elif rq != 1:
                    side_exc += 1
            if k <= 2 and fs and fs[0] != leg:
                q = fs[0]
                smallest.append((n, k, '-' if s == -1 else '+', q, '+1' if q % M == 1 else '-1', X % q))
say(f"P2 admissibility exceptions (q not +-1 mod 3^(k+1)), levels 1..3: {adm_exc}")
say(f"P2 half exceptions ((AB|q) != eps): {half_exc}; side-law exceptions: {side_exc} of {side_rows} factor rows")
for k in (1, 2, 3):
    c = nfac[k]
    say(f"level {k}: distinct prime factors found per leg (level 1 full, levels 2, 3 below 10^6): "
        f"mean {sum(c) / len(c):.3f}, max {max(c)}, legs with none found {c.count(0)} of {len(c)}")

# pairwise coprimality, levels 0..5
cop_exc = 0
pairs = 0
for n in bases:
    legs = []
    y = 6 * n
    for k in range(6):
        legs += [(k, -1, y - 1), (k, 1, y + 1)]
        y = T(y)
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            pairs += 1
            if gcd(legs[i][2], legs[j][2]) != 1:
                cop_exc += 1
say(f"P2 pairwise coprimality of the 12 legs of levels 0..5: {pairs} pairs, exceptions {cop_exc}")

# tooth counts and nesting, gears q < 3000, levels 0..4
cnt_exc = nest_exc = 0
gears = 0
for q in primerange(5, 3000):
    gears += 1
    vals = list(range(q))
    teeth = []
    for k in range(5):
        M = 3 ** (k + 1)
        mi = [x for x in range(q) if vals[x] == 1]
        pl = [x for x in range(q) if vals[x] == q - 1]
        want = 3 ** k if (q % M in (1, M - 1)) else 0
        if len(mi) != want or len(pl) != want:
            cnt_exc += 1
        teeth.append((set(mi), set(pl)))
        if k >= 1 and want:
            for side in (0, 1):
                img = {}
                for x in teeth[k][side]:
                    t = T(x) % q
                    img[t] = img.get(t, 0) + 1
                if set(img) != teeth[k - 1][side] or any(v != 3 for v in img.values()):
                    nest_exc += 1
        vals = [T(v) % q for v in vals]
    # vals now holds T^5; teeth[k] uses T^k(x) via vals before update
say(f"P2 tooth counts, {gears} gears q < 3000, levels 0..4: count exceptions {cnt_exc}; 3-to-1 nesting exceptions "
    f"{nest_exc}")

# Lucas images
img_exc = 0
imgs = 0
for n in bases:
    X = 6 * n
    for j in range(5, 244, 2):
        k, a = 0, j
        while a % 3 == 0:
            a //= 3
            k += 1
        if a == 1:
            continue
        imgs += 1
        V = lucV(X, j)
        Tk = lucV(X, 3 ** k)
        ok = (V - 1) % (Tk - 1) == 0 and (V + 1) % (Tk + 1) == 0 and V - 1 > Tk - 1
        img_exc += not ok
say(f"P2 Lucas images V_j(6n), odd j <= 243 not a power of 3: {imgs} images, exceptions {img_exc}")

# twin levels 1..5
twin = {k: [] for k in range(1, 6)}
small = list(primerange(5, 10 ** 5))
for n in bases:
    y = 6 * n
    for k in range(1, 6):
        y = T(y)
        M = 3 ** (k + 1)
        both = True
        for leg in (y - 1, y + 1):
            if any(leg % q == 0 for q in small if q % M in (1, M - 1) and q < leg):
                both = False
                break
            if not isprime(leg):
                both = False
                break
        if both:
            twin[k].append(n)
say(f"P3 twin levels: { {k: v for k, v in twin.items()} }")

say("P4 smallest gear of every composite leg at levels 1, 2: (n, level, side, q, q mod 3^(k+1), 6n mod q)")
for row in smallest:
    say(f"  {row}")
say(f"P4 rows: {len(smallest)}")
with open("session113_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
