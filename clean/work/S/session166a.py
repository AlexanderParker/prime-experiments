"""Session 166 part 1: the gate (frame facts, one D value on the class-14 line) and the complete level-1 count.

Run: uv run --no-project --with sympy --with mpmath --with python-flint --with numpy python session166a.py
Output: session166a_out.txt (paths relative to this script).
"""
import os, sys, math
from fractions import Fraction
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s)


def T(x):
    return x ** 3 - 3 * x


def F(v):
    return 6 * 3 ** v - 1


def window_twins(v):
    N = 2 * 3 ** (v + 1); X = F(v) ** 2; out = []
    c = N
    while c + 1 <= X:
        if sp.isprime(c - 1) and sp.isprime(c + 1):
            out.append((c - 1, c + 1))
        c += N
    return out


# ---------------- level 1 arithmetic in the basis 1, c1, c2 (c_k = zeta_9^k + zeta_9^-k)
M1 = [[0, 2, -1], [1, 0, 1], [0, 1, 0]]     # multiplication by c1, columns c1*1, c1*c1, c1*c2
M2 = [[0, -1, 2], [0, 1, -1], [1, 0, -1]]   # multiplication by c2


def norm1(z):
    z0, z1, z2 = z
    m = [[z0 * (i == j) + z1 * M1[i][j] + z2 * M2[i][j] for j in range(3)] for i in range(3)]
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def members(z):
    z0, z1, z2 = z
    return norm1((1 - z0, -z1, -z2)), norm1((1 + z0, z1, z2))


def emul(p, q):
    x1, y1 = p; x2, y2 = q
    return (x1 * x2 - y1 * y2, x1 * y2 + x2 * y1 - y1 * y2)


UNITS = [(1, 0), (-1, 0), (0, 1), (0, -1), (-1, -1), (1, 1)]   # +-1, +-omega, +-omega^2 (omega^2 = -1 - omega)


def canon(z):
    """Z up to Galois (omega on the trace-free part) and the mirror Z -> -Z."""
    z0, z1, z2 = z
    best = None
    a = (z1, z2)
    for k in range(3):
        for s in (1, -1):
            key = (s * z0, s * a[0], s * a[1])
            if best is None or key < best:
                best = key
        a = emul(a, (0, 1))
    return best


def level1_count(B, twins, show=False):
    X = 289; C = X - 1
    R = int(math.isqrt(4 * B // 3)) + 2
    pts = {}           # canonical Z -> data
    nsurv = 0
    for x0 in range(-R, R + 1, 64):
        xs = np.arange(x0, min(x0 + 64, R + 1), dtype=np.int64)
        ys = np.arange(-R, R + 1, dtype=np.int64)
        x = xs[:, None] * np.ones_like(ys)[None, :]; y = np.ones_like(xs)[:, None] * ys[None, :]
        N = x * x - x * y + y * y
        ok = (N <= B) & (N > 0) & (np.gcd(x, y) == 1)
        b2x = x * x - y * y; b2y = 2 * x * y - y * y          # beta^2
        b3x = b2x * x - b2y * y; b3y = b2x * y + x * b2y - b2y * y   # beta^3 = a + b omega
        Fv = np.abs(b3x + b3y).astype(np.float64); Gv = np.abs(b3x - b3y).astype(np.float64)
        Nf = N.astype(np.float64)
        keep = ok & ((Fv <= np.sqrt(3 * Nf + C) + 1) | (Gv <= np.sqrt(Nf + C / 3.0) + 1))
        for i, j in zip(*np.nonzero(keep)):
            bx, by = int(x[i, j]), int(y[i, j]); nb = int(N[i, j])
            nsurv += 1
            beta2 = emul((bx, by), (bx, by))
            beta3 = emul(beta2, (bx, by))
            Fq, Gq = beta3[0] + beta3[1], beta3[0] - beta3[1]
            for e in UNITS:
                al = emul(e, beta2)
                z1 = (nb, al[0], al[1])
                a1, b1 = members(z1)
                assert a1 + b1 == 2, (bx, by, e)
                c1 = a1 - 1
                A = c1 + 3 * nb
                assert A in (Fq * Fq, 3 * Gq * Gq), (bx, by, e, A, Fq, Gq)
                typ = 'T' if A == Fq * Fq else 'S'
                for d in range(1, C + 1):
                    c = A * d ** 3 - 3 * nb * d
                    if abs(c) > C:
                        if A * d * d > 3 * nb and d > 1:
                            break
                        continue
                    for sd in (d, -d):
                        z = (sd * nb, sd * al[0], sd * al[1])
                        a, b = members(z)
                        assert a + b == 2 and a == 1 + sd * (A * d * d - 3 * nb), (z, a, b)
                        assert abs(a) <= X and abs(b) <= X
                        k = canon(z)
                        if k not in pts:
                            pts[k] = dict(z=k, mem=members(k), beta=(bx, by), N=nb, d=d, typ=typ, A=A)
    # the origin
    pts[(0, 0, 0)] = dict(z=(0, 0, 0), mem=(1, 1), beta=None, N=0, d=0, typ='-', A=0)
    rows = sorted(pts.values(), key=lambda r: (abs(r['mem'][0] - 1), r['z']))
    tw = {p: [] for p, q in twins}
    for r in rows:
        a, b = r['mem']
        for p, q in twins:
            if (a, b) in ((-p, q), (q, -p)):
                tw[p].append(r)
    return rows, tw, nsurv


def main():
    say('Session 166 part 1: gate and complete level-1 count')
    say()
    say('== 1. F_v^2, v = 1..5')
    for v in range(1, 6):
        say('v=%d  F_v=%d  F_v^2=%d' % (v, F(v), F(v) ** 2))
    say()
    say('== 2. disc of T^v(x) + 1 (minimal polynomial of theta_v), against 3^((n(2v+1)-1)/2)')
    x = sp.symbols('x')
    for v in range(1, 4):
        P = x
        for _ in range(v):
            P = sp.expand(P ** 3 - 3 * P)
        P = sp.expand(P + 1)
        D = sp.discriminant(P, x)
        n = 3 ** v
        e = (n * (2 * v + 1) - 1) // 2
        say('v=%d  n=%d  disc=%s  factorint=%s  formula 3^%d  match=%s  irreducible=%s'
            % (v, n, 'big' if v == 3 else D, sp.factorint(D), e, D == 3 ** e, sp.Poly(P, x).is_irreducible))
    say('conductor-discriminant sum  sum_{j=1..v} 2*3^(j-1)*(j+1)  against (n(2v+1)-1)/2:')
    for v in range(1, 6):
        s = sum(2 * 3 ** (j - 1) * (j + 1) for j in range(1, v + 1))
        n = 3 ** v
        say('  v=%d  sum=%d  formula=%d  match=%s' % (v, s, (n * (2 * v + 1) - 1) // 2, s == (n * (2 * v + 1) - 1) // 2))
    say()
    say('== 3. window twins of level >= v (2*3^(v+1) | p+1, p+2 <= F_v^2, both prime)')
    TW = {}
    for v in range(1, 6):
        TW[v] = window_twins(v)
        say('v=%d  count=%d' % (v, len(TW[v])))
        if v <= 4:
            say('   ' + ' '.join('%d' % ((p + 1) // 6) for p, q in TW[v]) + '   (columns y = (p+1)/6)')
    say('v=5 full list (p, p+2):')
    L = TW[5]
    for i in range(0, len(L), 6):
        say('   ' + '  '.join('(%d, %d)' % pq for pq in L[i:i + 6]))
    say()
    say('== 4. D on the class-14 line, z(lambda) = (2, -2, -1) + lambda (-1, 1, -2), g fixed')
    import session165a as S
    beta = [2, 0, -1, 0, 1, -1]
    one = S.kb((1, 0, 0))
    found = None
    for sb in (1, -1):
        bt = [sb * c for c in beta]
        btb = S.conjF(bt)
        Bq = S.fm(bt, btb)
        Qq = S.fadd(S.fm(S.fm(S.fm(btb, btb), btb), S.ZETA), S.fm(S.fm(S.fm(bt, bt), bt), S.ZETAI))
        for tv in (1, -1):
            t = S.kb((tv, 0, 0))
            def mem(zt, t=t, Bq=Bq, Qq=Qq):
                z = S.kb(zt)
                a = S.Phi(S.fsub(one, z), t, Bq, Qq); b = S.Phi(S.fadd(one, z), S.fsc(-1, t), Bq, Qq)
                return S.N1F(a), S.N1F(b)
            m1 = mem((2, -2, -1)); m0 = mem((1, -1, -3))
            say('beta sign %+d, t = %+d: members at z=(2,-2,-1): %s; at z=(1,-1,-3): %s' % (sb, tv, m1, m0))
            if set(m1) == {271, -269} and set(m0) == {-107, 109} and found is None:
                found = mem
    for lam in (2,):
        zt = (2 - lam, -2 + lam, -1 - 2 * lam)
        a, b = found(zt)
        say('lambda=%d  z=%s  N_1(a)=%s  N_1(b)=%s  D = N_1(a)+N_1(b)-2 = %s' % (lam, zt, a, b, a + b - 2))
    say()
    say('== 5. complete level-1 count (CE1/CR1), window |c| <= 288, two box sizes in N(beta)')
    twins1 = TW[1]
    res = {}
    for B in (10 ** 4, 10 ** 6):
        rows, tw, ns = level1_count(B, twins1)
        res[B] = (rows, tw)
        say('N(beta) <= %d: survivors of the prefilter %d; window points up to Galois and mirror: %d (origin included)'
            % (B, ns, len(rows)))
        say('   twin points per window twin: ' + ', '.join('(%d,%d): %d' % (p, p + 2, len(tw[p])) for p, q in twins1))
    rowsA, twA = res[10 ** 4]; rowsB, twB = res[10 ** 6]
    same = [r['z'] for r in rowsA] == [r['z'] for r in rowsB]
    say('the two box sizes give the same point set: %s' % same)
    say()
    say('every window point of A_1 (N(beta) <= 10^6), up to Galois and mirror; members a = N(1-Z), b = N(1+Z):')
    say('| Z (z0, z1, z2) | a | b | c = a - 1 | beta | N(beta) | d | type | A | twin |')
    say('|---|---|---|---|---|---|---|---|---|---|')
    for r in rowsB:
        a, b = r['mem']
        twl = ''
        for p, q in twins1:
            if (a, b) in ((-p, q), (q, -p)):
                twl = '(%d, %d)' % (p, q)
        say('| %s | %d | %d | %d | %s | %d | %d | %s | %d | %s |' % (r['z'], a, b, a - 1, r['beta'], r['N'], r['d'],
                                                                 r['typ'], r['A'], twl))
    from collections import Counter
    cm = Counter(abs(r['mem'][0] - 1) for r in rowsB)
    say()
    say('points by |c| = |a - 1|: ' + ', '.join('%d: %d' % kv for kv in sorted(cm.items())))
    small = sum(1 for r in rowsB if min(abs(r['mem'][0]), abs(r['mem'][1])) in (1, 3))
    say('points with a member of absolute value 1 or 3: %d of %d' % (small, len(rowsB)))
    say('twin points: %d (mean per window twin %.3f)' % (sum(len(twB[p]) for p, q in twins1),
                                                       sum(len(twB[p]) for p, q in twins1) / len(twins1)))
    with open(os.path.join(HERE, 'session166a_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
