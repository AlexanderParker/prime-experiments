# Session 164, line S, part 2 (level 2): the chord law CHL / CHL+ (pre-registered in session164.md section 5).
# For two points P_1, P_2 of A_2 over one image (tangent when P_1 = P_2), the third point P_3 = (z_3, m_3) of the
# parabola m = e z^2 + b z + c (e = +-2) lifts: u_3 zeta_9^-1 = gbar_3^3 with gbar_3 in L = Q(zeta_9), where
# u_3 = (q_3 + m_3 sqrt(-3))/2, q_3 = delta + 2 z_3^3 - (sigma + 2) z_3. The cube root is found numerically and then
# certified exactly (gbar_3^3 == u_3 zeta_9^-1 in exact rational arithmetic). Then Y_3 = z_3 + gbar_3 zeta + g_3 zeta^-1.
# Part A: the reading pairs (107, 109), (269, 271): the manager's four lifts and every chord and tangent.
# Part B: the 584 rows of the six test pairs: every tangent at every point on file and every chord.
# Usage: session164b.py   (writes session164b_out.txt)
import os, sys, itertools, math
from fractions import Fraction
from collections import defaultdict
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A
import session163b as B
import session164a as S1

mp.mp.dps = 80
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


KS = (1, 2, 4, 5, 7, 8)
ZV = {k: mp.exp(2j * mp.pi * k / 9) for k in KS}
V = mp.matrix([[ZV[k] ** i for i in range(6)] for k in KS])
VI = V ** -1
ZETA_INV = A.R9.mono(-1)  # zeta_9^-1 as integer list


def evalL(c, k):
    return mp.fsum(mp.mpf(x.numerator) / x.denominator * ZV[k] ** i for i, x in enumerate(c) if x)


def qmul(a, b):
    return A.qmul9(a, b)


def cube_root_L(alpha, D):
    """alpha in L (6 Fractions, power basis). Returns gbar (6 Fractions) with gbar^3 == alpha exactly, D*gbar integral
    expected; or None."""
    vals = {k: evalL(alpha, k) for k in KS}
    cr = {}
    for k in (1, 2, 4):
        r0 = mp.root(vals[k], 3) if vals[k] != 0 else mp.mpc(0)
        cr[k] = [r0 * mp.exp(2j * mp.pi * t / 3) for t in range(3)]
    for c1, c2, c4 in itertools.product(range(3), repeat=3):
        v = {1: cr[1][c1], 2: cr[2][c2], 4: cr[4][c4]}
        v[8] = mp.conj(v[1]); v[7] = mp.conj(v[2]); v[5] = mp.conj(v[4])
        c = VI * mp.matrix([v[k] for k in KS])
        ok = True; out = []
        for i in range(6):
            x = c[i] * D
            if abs(mp.im(x)) > mp.mpf(10) ** -30 or abs(mp.re(x) - mp.nint(mp.re(x))) > mp.mpf(10) ** -30:
                ok = False; break
            out.append(Fraction(int(mp.nint(mp.re(x))), D))
        if ok:
            g3 = qmul(qmul(out, out), out)
            if g3 == list(alpha):
                return out
    return None


def y_from(z, gb):
    """z: K_1 basis (3 Fractions), gb: gbar in power basis. Y in basis 1, c_1 .. c_8 of level 2."""
    g = B.galk(gb, 8)  # conj: zeta -> zeta^-1
    c0, c1, c2, c3, c4, c5 = g
    Z1, Z8, Z7, Z4 = c0, c3, -c4, -c5
    Z2, Z5 = c1 - c4, c2 - c5
    return (z[0], Z1, Z2, z[1], Z4, Z5, z[2], Z7, Z8)


def lift2(sig9, dl9, z3, m3):
    """sig9, dl9: Fraction lists in Z[zeta_9]; z3, m3: K_1 elements (Fraction lists). Returns (status, Y, D)."""
    zb = B.basis(z3)
    D = 1
    for x in zb:
        D = D * x.denominator // math.gcd(D, x.denominator)
    one = B.K((1, 0, 0))
    q3 = B.sub(B.add(dl9, B.sc(2, B.mul(z3, B.mul(z3, z3)))), B.mul(B.add(sig9, B.sc(2, one)), z3))
    s3 = [Fraction(x) for x in A.SQRTM3]
    u3 = B.sc(Fraction(1, 2), B.add(q3, B.mul(m3, s3)))
    alpha = B.mul(u3, [Fraction(x) for x in ZETA_INV])
    gb = cube_root_L(alpha, D)
    if gb is None:
        return 'none', None, D
    Y = y_from(zb, gb)
    return ('integral' if D == 1 else 'rational'), Y, D


def conjugates(Y):
    """the three relative conjugates (gbar -> gbar omega)."""
    zb = (Y[0], Y[3], Y[6])
    g = [Y[1], Y[2] - Y[7], Y[5] - Y[4], Y[8], -Y[7], -Y[4]]  # g in power basis
    gb = B.galk([Fraction(x) for x in g], 8)
    out = []
    w = [Fraction(x) for x in A.R9.mono(3)]
    for t in range(3):
        out.append(tuple(int(x) for x in y_from(zb, gb)))
        gb = B.mul(gb, w)
    return out


def load():
    rows = A.load_rows()
    D = []
    for pr, Aa, Bb, Zc in rows:
        D.append((pr, Zc))
    return D


def run_pairs(pairs, label, data):
    say('### %s' % label); say()
    say('| pair | points (image, z) | tangent third points | chord third points | lift integral | lift rational | no lift | '
        'integral lifts with the members of the pair | integral lifts new (not on file) |')
    say('|---|---|---|---|---|---|---|---|---|')
    newpts = []; fails = []
    for pr in pairs:
        pts = defaultdict(dict)
        files = set()
        for c in data[pr]:
            pts[(c['sig'], c['dl'])].setdefault(c['z'], c)
            files.add(tuple(c['Z']))
        sc = defaultdict(int)
        for img, byz in sorted(pts.items()):
            c0 = next(iter(byz.values()))
            sig9 = [Fraction(x) for x in c0['sig9']]; dl9 = [Fraction(x) for x in c0['dl9']]
            cs, kap = B.Fpoly(sig9, dl9)
            P = {zz: (B.K(zz), B.K(c['m'])) for zz, c in byz.items()}
            jobs = [(a, a, 'tangent') for a in sorted(P)] + [(a, b, 'chord') for a, b in itertools.combinations(sorted(P), 2)]
            for a, b, kind in jobs:
                for e in (2, -2):
                    r = S1.third_point(cs, P[a], P[b], e)
                    if r is None:
                        sc['inf'] += 1; continue
                    sc[kind] += 1
                    st, Y, Dn = lift2(sig9, dl9, r[0], r[1])
                    sc[st] += 1
                    if st == 'none':
                        fails.append((pr, img, a, b, e, B.basis(r[0])))
                    if st == 'integral':
                        Yi = tuple(int(x) for x in Y)
                        cc = A.coords_of_row(Yi)
                        okm = (cc['Nm'], cc['Np']) == (c0['Nm'], c0['Np'])
                        sc['memok'] += okm
                        if Yi not in files and kind == 'chord' or Yi not in files and kind == 'tangent':
                            if Yi not in files:
                                sc['new'] += 1
                                newpts.append((pr, img, a, b, e, kind, Yi, cc['Nm'], cc['Np'], conjugates(Yi)))
        say('| %s | %d | %d | %d | %d | %d | %d | %d | %d |' % (
            pr, sum(len(v) for v in pts.values()), sc['tangent'], sc['chord'], sc['integral'], sc['rational'], sc['none'],
            sc['memok'], sc['new']))
    say()
    if fails:
        say('Third points with no lift:')
        for f in fails:
            say('- %s' % (f,))
    else:
        say('- Every third point lifts (CHL+), each certified by gbar_3^3 = u_3 zeta_9^-1 in exact arithmetic.')
    say()
    if newpts:
        say('Integral lifts not on file (new points of A_2, third points of chords through points on file):'); say()
        for pr, img, a, b, e, kind, Yi, nm, npl, conj in newpts:
            say('- pair %s, image sigma = %s, delta = %s; %s through z = %s and %s, e = %+d: z_3 = %s; Y = %s; '
                'N_2(1 - Y) = %d, N_2(1 + Y) = %d; relative conjugates %s.' % (
                    pr, A.tfmt(img[0]), A.tfmt(img[1]), kind, A.tfmt(a), A.tfmt(b), e, A.tfmt((Yi[0], Yi[3], Yi[6])),
                    A.tfmt(Yi), nm, npl, ', '.join(A.tfmt(x) for x in conj)))
        say()
    return newpts, fails


def main():
    say('# Session 164 part 2: level 2, the chord law CHL / CHL+ (session164b.py)'); say()
    reading = ((107, 109), (269, 271))
    data = defaultdict(list)
    for pr, Zc in load():
        if pr in reading:
            c = A.coords_of_row(Zc); data[pr].append(c)
    say('## A. Reading pairs'); say()
    # the manager's four lifts
    mgr = {((4, 3, 0), (-3, 2, 4)): [(6, -6, 4, -1, -1, 4, -5, 6, -4), (6, 2, -6, -1, 5, 1, -5, -2, 6), (6, 4, 2, -1, -4, -5, -5, -4, -2)],
           ((19, -15, 6), (-8, 4, -3)): [(-1, -6, -10, -3, 12, 19, 13, 2, -4), (-1, 2, -2, -3, 7, -12, 13, -12, 6), (-1, 4, 12, -3, -19, -7, 13, 10, -2)]}
    npA, fA = run_pairs(reading, 'Reading pairs: every tangent and every chord', data)
    for img, zs in mgr.items():
        got = [set(x[9]) for x in npA if (x[1][0], x[1][1]) == img]
        say('- Gate, the manager\'s lifts over sigma = %s, delta = %s: %s' % (
            A.tfmt(img[0]), A.tfmt(img[1]), 'reproduced' if any(set(zs) == g for g in got) else 'NOT reproduced'))
    say()
    # ---------------- the test on the 584 rows (pre-registered)
    say('## B. The test on the 584 rows of the six test pairs (pre-registered in session164.md section 5)'); say()
    test = ((431, 433), (809, 811), (1619, 1621), (1997, 1999), (2267, 2269), (2591, 2593))
    data2 = defaultdict(list)
    n = 0
    for pr, Zc in load():
        if pr in test:
            c = A.coords_of_row(Zc); data2[pr].append(c); n += 1
    say('Rows read: %d.' % n); say()
    npB, fB = run_pairs(test, 'Test pairs: every tangent and every chord', data2)
    with open(os.path.join(HERE, 'session164b_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
