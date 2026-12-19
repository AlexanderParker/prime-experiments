# Session 163, line S, part 2: the fibre of A_2 over an image (sigma, delta) as a curve, read on the two reading pairs.
# Over (sigma, delta) a point is z in O_1 with g_z(Y) = Y^3 - 3z Y^2 + (sigma - 1) Y + 3z - delta having a root in O_2.
# With n = z^2 - kappa and q = delta + 2z^3 - (sigma + 2) z, the root exists only if 3 m^2 = F(z) := 4n^3 - q^2 with m in K_1:
#   F(z) = 12 z^4 - 4 delta z^3 + (3 kappa^2 - 18 kappa - 9) z^2 + 6 (1 + kappa) delta z - (4 kappa^3 + delta^2),
# a quartic (genus 1 when squarefree) with the two K_1-points at infinity m / z^2 = +-2.
# Checks (exact in K_1), on the 1334 rows of the two reading pairs only: F(z) = 3 m^2; disc_z F != 0 on every (sigma, delta);
# for the fibres with two or three z: the third point of the parabola m = e z^2 + b z + c (e = +-2) through two of them.
# Usage: session163b.py   (writes session163b_out.txt)
import os, sys
from fractions import Fraction
from collections import defaultdict
import itertools
import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A

R9 = A.R9
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def K(t):
    """K_1 element (basis 1, c_1, c_2; ints or Fractions) -> Z[zeta_9] list of Fractions."""
    e = [Fraction(0)] * 6
    b = A.k1_from_basis((1, 0, 0)); c1 = A.k1_from_basis((0, 1, 0)); c2 = A.k1_from_basis((0, 0, 1))
    for coef, vec in zip(t, (b, c1, c2)):
        for i in range(6):
            e[i] += Fraction(coef) * vec[i]
    return e


def mul(a, b):
    return A.qmul9(a, b)


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def sc(k, a):
    return [Fraction(k) * x for x in a]


def galk(a, k):
    c = [Fraction(0)] * 9
    for i, x in enumerate(a):
        c[(i * k) % 9] += x
    # reduce mod x^6 + x^3 + 1
    for i in range(8, 5, -1):
        t = c[i]
        if t:
            c[i] = 0; c[i - 3] -= t; c[i - 6] -= t
    return c[:6]


def N1(a):
    p = mul(mul(a, galk(a, 2)), galk(a, 4))
    assert all(x == 0 for x in p[1:])
    return p[0]


def inv(a):
    nn = N1(a)
    adj = mul(galk(a, 2), galk(a, 4))
    return [x / nn for x in adj]


def basis(a):
    return A.k1_basis_q(a)


def tf(t):
    return '(%s)' % ', '.join(str(x) for x in t)


def Fpoly(sig, dl):
    """coefficients f0..f4 of F(z) as K_1 elements."""
    one = K((1, 0, 0))
    kap = sc(Fraction(1, 3), sub(sig, one))
    k2 = mul(kap, kap); k3 = mul(k2, kap)
    f4 = K((12, 0, 0))
    f3 = sc(-4, dl)
    f2 = add(sub(sc(3, k2), sc(18, kap)), K((-9, 0, 0)))
    f1 = sc(6, mul(add(one, kap), dl))
    f0 = sc(-1, add(sc(4, k3), mul(dl, dl)))
    return [f0, f1, f2, f3, f4], kap


def peval(cs, z):
    r = [Fraction(0)] * 6
    p = K((1, 0, 0))
    for c in cs:
        r = add(r, mul(c, p)); p = mul(p, z)
    return r


def disc_numeric(cs, k):
    """discriminant of the quartic at the real embedding zeta_9 -> exp(2 pi i k / 9); exact integers via sympy."""
    vals = []
    for c in cs:
        b = basis(c)
        vals.append(sp.nsimplify(0) + sp.Rational(b[0]) + sp.Rational(b[1]) * sp.Symbol('c1') + sp.Rational(b[2]) * sp.Symbol('c2'))
    return vals


def main():
    mp.mp.dps = 60
    rows = A.load_rows()
    D = []
    for pr, Aa, Bb, Zc in rows:
        if pr in ((107, 109), (269, 271)):
            c = A.coords_of_row(Zc); c['pair'] = pr; D.append(c)
    say('# Session 163 part 2: the fibre over (sigma, delta), reading pairs (107, 109) and (269, 271) only (session163b.py)'); say()
    # F(z) = 3 m^2 on every row
    bad = 0
    for c in D:
        cs, kap = Fpoly([Fraction(x) for x in c['sig9']], [Fraction(x) for x in c['dl9']])
        z = [Fraction(x) for x in c['z9']]
        m = K(c['m'])
        if peval(cs, z) != sc(3, mul(m, m)):
            bad += 1
    say('- F(z) = 3 m^2 (the quartic in z read off (sigma, delta)): fails on %d of %d rows.' % (bad, len(D)))
    # discriminant of F in z, numerically at the three real embeddings, product = norm (rounded)
    zs = sp.Symbol('z')
    a0, a1, a2, a3, a4 = sp.symbols('a0:5')
    disc_gen = sp.discriminant(a4 * zs ** 4 + a3 * zs ** 3 + a2 * zs ** 2 + a1 * zs + a0, zs)
    dfun = sp.lambdify((a0, a1, a2, a3, a4), disc_gen, 'mpmath')
    fib = defaultdict(list)
    for c in D:
        fib[(c['pair'], c['sig'], c['dl'])].append(c)
    zero = 0; minlog = None
    for (pr, sg, dl), cs_ in fib.items():
        cs, kap = Fpoly([Fraction(x) for x in cs_[0]['sig9']], [Fraction(x) for x in cs_[0]['dl9']])
        prod = mp.mpf(1)
        for k in (1, 2, 4):
            c1 = 2 * mp.cos(2 * mp.pi * k / 9); c2 = 2 * mp.cos(4 * mp.pi * k / 9)
            ev = [mp.mpf(b[0].numerator) / b[0].denominator + mp.mpf(b[1].numerator) / b[1].denominator * c1 +
                  mp.mpf(b[2].numerator) / b[2].denominator * c2 for b in (basis(x) for x in cs)]
            prod *= dfun(*ev)
        if abs(prod) < mp.mpf('0.5'):
            zero += 1
    say('- The quartic F has a repeated root (norm of disc_z F = 0) on %d of the %d (pair, sigma, delta) of the reading pairs.' % (zero, len(fib)))
    say()
    # the multi-z fibres of the reading pairs
    say('## The fibres with two or three z (reading pairs): third point of the parabola m = e z^2 + b z + c through two of them'); say()
    say('| pair | sigma | delta | z_i (m_i) | e | third point z_3 | z_3 integral | z_3 in the fibre on file |')
    say('|---|---|---|---|---|---|---|---|')
    stats = defaultdict(int)
    for (pr, sg, dl), cs_ in sorted(fib.items()):
        if pr not in ((107, 109), (269, 271)):
            continue
        byz = {}
        for c in cs_:
            byz.setdefault(c['z'], c)
        if len(byz) < 2:
            continue
        cs, kap = Fpoly([Fraction(x) for x in cs_[0]['sig9']], [Fraction(x) for x in cs_[0]['dl9']])
        pts = [(K(zz), K(c['m'])) for zz, c in sorted(byz.items())]
        zset = set(byz.keys())
        for (i, P), (j, Q) in itertools.combinations(enumerate(pts), 2):
            for e in (2, -2):
                z1, m1 = P; z2, m2 = Q
                E = K((e, 0, 0))
                b = mul(sub(sub(m1, mul(E, mul(z1, z1))), sub(m2, mul(E, mul(z2, z2)))), inv(sub(z1, z2)))
                cc = sub(sub(m1, mul(E, mul(z1, z1))), mul(b, z1))
                G3 = sub(cs[3], sc(2, mul(E, b)))
                G2 = sub(sub(sc(Fraction(1, 3), cs[2]), mul(b, b)), sc(2, mul(E, cc)))
                G3 = sc(Fraction(1, 3), cs[3]); G3 = sub(G3, sc(2, mul(E, b)))
                if all(x == 0 for x in G3):
                    z3t = 'at infinity'; integ = '-'; onf = '-'
                    stats['inf'] += 1
                else:
                    z3 = sub(sub(sc(-1, mul(G2, inv(G3))), z1), z2)
                    zb = basis(z3)
                    integ = all(x.denominator == 1 for x in zb)
                    onf = tuple(int(x) for x in zb) in zset if integ else False
                    z3t = tf(zb)
                    stats['int' if integ else 'frac'] += 1
                    stats['onfile'] += bool(onf)
                say('| %s | %s | %s | %s (%s), %s (%s) | %+d | %s | %s | %s |' % (
                    pr, tf(sg), tf(dl), tf(basis(P[0])), tf(basis(P[1])), tf(basis(Q[0])), tf(basis(Q[1])), e, z3t, integ, onf))
    say()
    say('- Third points: integral %d, not integral %d, at infinity %d; of the integral ones on file %d.' % (
        stats['int'], stats['frac'], stats['inf'], stats['onfile']))
    with open(os.path.join(HERE, 'session163b_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
