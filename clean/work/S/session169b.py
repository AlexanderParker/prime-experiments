# Session 169, script b: goal tests of the new coupling ideas (levels 1 to 5 only).
#   Part 1: idea 44-i (two divisibilities at one fixed base) against one divisibility, k = 1..5, bases n <= 200,
#           with the expectations from the actual twin columns and the smooth model over all levels.
#   Part 2: goal test of the next statement UQL (the unit image at the members), L = 1, 2.
# Run: uv run --no-project --with sympy --with numpy python session169b.py > session169b_out.txt
import math
import numpy as np
from sympy import factorint, isprime

U64 = np.uint64


def mulmod(a, b, n):
    return (a * b) % n


def powmod_vec(base, d, n):
    """base^d mod n elementwise; base, d, n uint64 arrays, n < 2^32."""
    res = np.ones_like(n)
    bp = base % n
    dd = d.copy()
    for _ in range(33):
        bit = (dd & U64(1)).astype(bool)
        res = np.where(bit, mulmod(res, bp, n), res)
        bp = mulmod(bp, bp, n)
        dd = dd >> U64(1)
    return res


def is_prime_vec(n):
    """deterministic Miller-Rabin for odd 5 <= n < 3215031751 (bases 2, 3, 5, 7)."""
    n = n.astype(U64)
    d = n - U64(1)
    s = np.zeros(n.shape, dtype=np.int64)
    while True:
        ev = (d & U64(1)) == 0
        if not ev.any():
            break
        d = np.where(ev, d >> U64(1), d)
        s += ev
    ok = np.ones(n.shape, dtype=bool)
    for a in (2, 3, 5, 7):
        x = powmod_vec(np.full(n.shape, a, dtype=U64), d, n)
        good = (x == 1) | (x == n - U64(1)) | (n == a)
        for r in range(1, int(s.max()) + 1):
            x = mulmod(x, x, n)
            good |= (x == n - U64(1)) & (r < s)
        ok &= good
    return ok


print("=" * 100)
print("Part 1. Idea 44-i: two divisibilities at one fixed base, against one divisibility")
print("=" * 100)
print("Columns y = 3^k w > 0 with 6y + 1 < F_k^3 and both members prime (twin columns of level >= k, window and band).")
print("For base n and sign s = +-1: the double tooth s*y at level k means (36y^2 - 1) | T^k(6n) - 6 s y, i.e.")
print("p = 6y - 1 | T^k(6n) - s and q = 6y + 1 | T^k(6n) + s. One divisibility: p or q divides one of the two legs.")
print()
NB = 200
rows = []
for k in range(1, 6):
    N = 6 * 3 ** k
    F3 = (N - 1) ** 3
    wmax = (F3 - 2) // N
    w = np.arange(1, wmax + 1, dtype=np.int64)
    c = N * w
    c = c[c + 1 < F3]
    w = c // N
    p = (c - 1).astype(U64)
    q = (c + 1).astype(U64)
    tw = is_prime_vec(p) & is_prime_vec(q)
    p, q, cw, ww = p[tw], q[tw], c[tw], w[tw]
    F2 = (N - 1) ** 2
    nwin = int(np.sum(cw + 1 < F2))
    # expectations per base, from the actual twin columns
    pf = p.astype(np.float64)
    qf = q.astype(np.float64)
    E2 = float(np.sum(2.0 * 9.0 ** k / (pf * qf)))
    E1 = float(np.sum(2.0 * 3.0 ** k / pf + 2.0 * 3.0 ** k / qf))
    O2 = O1 = 0
    O2win = 0
    hits2 = []
    for n in range(1, NB + 1):
        xp = np.full(p.shape, 6 * n, dtype=U64) % p
        xq = np.full(q.shape, 6 * n, dtype=U64) % q
        for _ in range(k):
            t = mulmod(mulmod(xp, xp, p), xp, p)
            xp = (t + p - (U64(3) * xp) % p) % p
            t = mulmod(mulmod(xq, xq, q), xq, q)
            xq = (t + q - (U64(3) * xq) % q) % q
        plus = (xp == 1) & (xq == q - U64(1))
        minus = (xp == p - U64(1)) & (xq == 1)
        one = (xp == 1) | (xp == p - U64(1)) | (xq == 1) | (xq == q - U64(1))
        dbl = plus | minus
        O2 += int(dbl.sum())
        O2win += int((dbl & (cw + 1 < F2)).sum())
        O1 += int(one.sum())
        for i in np.nonzero(dbl)[0].tolist():
            hits2.append((n, "+" if plus[i] else "-", int(cw[i]) // 6, int(ww[i])))
    rows.append((k, len(p), nwin, E2, O2, O2win, E1, O1, hits2))
    print(f"k = {k}: twin columns of level >= k below F_k^3: {len(p)} ({nwin} in the window, {len(p) - nwin} in the band)")
    print(f"   two divisibilities (double tooth): expected per base {E2:.5f}, over n <= {NB}: expected {NB*E2:.2f}, "
          f"observed {O2} ({O2win} in the window)")
    print(f"   one divisibility (a member on a leg): expected per base {E1:.4f}, over n <= {NB}: expected {NB*E1:.1f}, "
          f"observed {O1}")
    print("   double-tooth hits (n, sign, y, w):", hits2 if hits2 else "none")
print()
print("Summary table:")
print(f"{'k':>2} {'twins':>6} {'E2/base':>9} {'obs2':>5} {'exp2':>7} {'E1/base':>8} {'obs1':>6} {'exp1':>8}")
for k, nt, nwin, E2, O2, O2win, E1, O1, _ in rows:
    print(f"{k:>2} {nt:>6} {E2:>9.5f} {O2:>5} {NB*E2:>7.2f} {E1:>8.4f} {O1:>6} {NB*E1:>8.1f}")
print()

print("Smooth model over all levels (twin probability 7.92/ln(6y)^2 per column, HEURISTIC):")
print("  E2s(k) = sum_{w>=1} (7.92/ln(6 3^k w)^2) * 1/(18 w^2)         (two divisibilities, both signs)")
print("  E1s(k) = sum_{w<=W_k} (7.92/ln(6 3^k w)^2) * 4/(6 w), W_k: band (one divisibility, four leg events)")


def E2s(k):
    s = 0.0
    lk = math.log(6 * 3 ** k)
    for w in range(1, 20001):
        s += 7.92 / (lk + math.log(w)) ** 2 / (18 * w * w)
    return s


def E1s(k):
    # sum over w <= W = 36*9^k (the band cap 6y < F^3 ~ 216 27^k gives w < 36 9^k), by integral past w = 10^4
    lk = math.log(6 * 3 ** k)
    W = 36 * 9 ** k
    s = 0.0
    top = min(W, 10000)
    for w in range(1, top + 1):
        s += 7.92 / (lk + math.log(w)) ** 2 * 4 / (6 * w)
    if W > top:
        # integral of (7.92*4/6) / (w (lk + ln w)^2) dw from top to W
        s += (7.92 * 4 / 6) * (1 / (lk + math.log(top)) - 1 / (lk + math.log(W)))
    return s


print(f"{'k':>4} {'E2s(k)':>11} {'k^2 E2s':>9} {'E1s(k)':>9} {'k E1s':>8}")
for k in [1, 2, 3, 4, 5, 10, 20, 50, 100]:
    a, b = E2s(k), E1s(k)
    print(f"{k:>4} {a:>11.6f} {k*k*a:>9.4f} {b:>9.5f} {k*b:>8.4f}")
tail2 = sum(E2s(k) for k in range(6, 201))
# beyond k = 200: E2s(k) ~ C2/k^2 with C2 = 200^2 E2s(200)
c2 = 200 ** 2 * E2s(200)
tail2 += c2 / 200.0
part1 = [sum(E1s(k) for k in range(1, K + 1)) for K in (5, 20, 100, 400)]
print(f"sum over k >= 6 of E2s(k) per base: {tail2:.5f} (finite: E2s ~ {c2:.3f}/k^2)")
print(f"partial sums of E1s(k) to K = 5, 20, 100, 400: " + ", ".join(f"{x:.3f}" for x in part1) +
      " (grows like log K: E1s ~ c/k)")
print()

print("=" * 100)
print("Part 2. Goal test of UQL: the image of the cyclotomic units of O_L in F_m* at the members m, L = 1, 2")
print("=" * 100)
print("K_L = Q(zeta_(3^(L+1)))^+. r = a root of T^L(x) + 1 mod m (the reduction of 2cos(2 pi/3^(L+1)) at one prime")
print("above m). Cyclotomic units xi_a = (zeta^a - zeta^-a)/(zeta - zeta^-1) = U_(a-1)(r), 1 < a < 3^(L+1)/2, 3 not | a,")
print("and -1. The image subgroup is Galois-stable, so it does not depend on the prime above m. index = [F_m* : image].")


def cheb_U(n, r, m):
    u0, u1 = 1, r % m
    if n == 0:
        return 1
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
    return idx, detail


for L in (1, 2):
    N = 6 * 3 ** L
    F3 = (N - 1) ** 3
    F2 = (N - 1) ** 2
    M = 3 ** (L + 1)
    avals = [a for a in range(2, (M - 1) // 2 + 1) if a % 3]
    tally = {}
    lines = []
    ycount = 0
    for w in range(1, (F3 - 2) // N + 1):
        c = N * w
        if c + 1 >= F3:
            break
        if not (isprime(c - 1) and isprime(c + 1)):
            continue
        ycount += 1
        res = []
        for mm in (c - 1, c + 1):
            x = np.arange(mm, dtype=np.int64)
            z = x.copy()
            for _ in range(L):
                z = ((z * z) % mm * z - 3 * z) % mm
            roots = np.nonzero(z == mm - 1)[0]
            assert len(roots) == 3 ** L, (mm, len(roots))
            r = int(roots[0])
            gens = [mm - 1] + [cheb_U(a - 1, r, mm) for a in avals]
            idx, det = index_of(gens, mm)
            side = "p" if mm == c - 1 else "q"
            tally[(side, idx)] = tally.get((side, idx), 0) + 1
            res.append(f"{mm}:{idx}" + (f"({'*'.join(det)})" if det else ""))
        lines.append(f"   6y={c:>7} {'win ' if c + 1 < F2 else 'band'}  " + "  ".join(res))
    print(f"L = {L}: {ycount} twin columns of level >= {L} below F_{L}^3 = {F3}; units used: -1 and xi_a, a = {avals}")
    for ln in lines:
        print(ln)
    print("   tally (member side, index): " + ", ".join(f"{k}: {v}" for k, v in sorted(tally.items())))
    print()
