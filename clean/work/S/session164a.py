# Session 164, line S, part 1 (level 1): the closed form CE1 read in the genus-1 fibres C_delta of FG1.
#   Gate on the 51 rows of session153a_v1.txt; the fibre over delta = 18 and -18 completed through the closed form
#   (bound N(beta) <= BOUND); the rulings (lines d Z_beta of the cone) on it; the chords and tangents (parabolas
#   m = e z^2 + b z + c, e = +-2) with the lift of every third point (CH1, pre-registered in session164.md section 5).
# Also the shared lift test used by session164b.py: does g_z(Y) = Y^3 - 3z Y^2 + (sigma - 1) Y + 3z - delta have a root
# in K_v (v = 1, 2), and is it integral.
# Usage: session164a.py   (writes session164a_out.txt)
import os, sys, re, itertools, math
from fractions import Fraction
from collections import defaultdict
import numpy as np
import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A
import session163b as B
import session161a as s161

mp.mp.dps = 60
OUT = []
BOUND = 100000


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


# ------------------------------------------------------------------ Z[omega], omega^2 = -1 - omega
def wmul(a, b):
    x1, y1 = a; x2, y2 = b
    return (x1 * x2 - y1 * y2, x1 * y2 + y1 * x2 - y1 * y2)


def wconj(a):
    x, y = a
    return (x - y, -y)


def wnorm(a):
    x, y = a
    return x * x - x * y + y * y


UNITS = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]
UNAME = {(1, 0): '1', (0, 1): 'w', (-1, -1): 'w^2', (-1, 0): '-1', (0, -1): '-w', (1, 1): '-w^2'}


def wfmt(a):
    return '%d%+dw' % a


# ------------------------------------------------------------------ level-1 points
def lev1_data(Zc):
    """Z = (z0, z1, z2) in basis 1, c_1, c_2 (N = 9): z0, g = z1 + z2 w, delta, u, q, m, members."""
    z0, z1, z2 = Zc
    e = A.k1_from_basis(Zc)
    one = A.R9.one()
    Nm = A.N1(A.R9.sub(one, e)); Np = A.N1(A.R9.add(one, e))
    g = (z1, z2)
    gb = wconj(g)
    u = wmul(wmul(wmul(gb, gb), gb), (0, 1))
    q = 2 * u[0] - u[1]
    m = u[1]
    return dict(Z=tuple(Zc), z0=z0, g=g, u=u, q=q, m=m, Nm=Nm, Np=Np, delta=(Np - Nm) // 2, sig=(Np + Nm) // 2)


def wsqrt(h):
    """exact square roots of h in Z[omega] (up to sign), or []."""
    x, y = h
    c = complex(x - y / 2, y * math.sqrt(3) / 2)
    r = c ** 0.5
    yy = round(2 * r.imag / math.sqrt(3)); xx = round(r.real + yy / 2)
    out = []
    for s in (1, -1):
        b = (s * xx, s * yy)
        if wmul(b, b) == h:
            out.append(b)
    return out


def wdiv(a, b):
    """a / b in Z[omega] or None."""
    nb = wnorm(b)
    t = wmul(a, wconj(b))
    if t[0] % nb or t[1] % nb:
        return None
    return (t[0] // nb, t[1] // nb)


def primitive(b):
    return math.gcd(b[0], b[1]) == 1


def ce1(z0, g):
    """the CE1 decomposition (d, beta, eps) with g = d eps beta^2, z0 = d N(beta), beta primitive, 3 not | N(beta)."""
    sols = []
    for d in sp.divisors(abs(z0)):
        for sd in (1, -1):
            dd = sd * d
            if z0 % dd or z0 // dd <= 0:
                continue
            Nb = z0 // dd
            if Nb % 3 == 0:
                continue
            for eps in UNITS:
                h = wdiv(g, (dd * eps[0], dd * eps[1]))
                if h is None:
                    continue
                for b in wsqrt(h):
                    if wnorm(b) == Nb and primitive(b):
                        sols.append((dd, b, eps))
    return sols


def Avals(b):
    c = wmul(wmul(b, b), b)
    a_, b_ = c
    return (a_ + b_) ** 2, 3 * (a_ - b_) ** 2


# ------------------------------------------------------------------ the lift test (levels 1 and 2)
LEV = {}


def lev(v):
    if v not in LEV:
        L = s161.Lev(v)
        Einv = np.array([[float(L.Einv[i, k]) for k in range(L.n)] for i in range(L.n)])
        LEV[v] = (L, Einv)
    return LEV[v]


def lift(v, sig, dl, z3):
    """sig, dl, z3: K_(v-1) elements in basis (Fractions); v = 1 (K_0 = Q: tuples of length 1) or 2.
    Returns (status, Y coords or None, D): status 'none' (no root in K_v), 'rational', 'integral'."""
    L, Einv = lev(v)
    if v == 1:
        tvals = [None]; Jt = {None: list(L.J)}
        ev = lambda x, t: float(x[0])
        evm = lambda x, t: mp.mpf(x[0].numerator) / x[0].denominator
    else:
        Jt = defaultdict(list)
        for j in L.J:
            t = L.fold(j) % 9
            t = min(t, 9 - t)
            Jt[t].append(j)
        tvals = sorted(Jt)
        def evm(x, t):
            c1 = 2 * mp.cos(2 * mp.pi * t / 9); c2 = 2 * mp.cos(4 * mp.pi * t / 9)
            return (mp.mpf(x[0].numerator) / x[0].denominator + mp.mpf(x[1].numerator) / x[1].denominator * c1 +
                    mp.mpf(x[2].numerator) / x[2].denominator * c2)
    D = 1
    for x in z3:
        D = D * Fraction(x).denominator // math.gcd(D, Fraction(x).denominator)
    roots = {}
    for t in tvals:
        s_, d_, z_ = evm(sig, t), evm(dl, t), evm(z3, t)
        rs = mp.polyroots([1, -3 * z_, s_ - 1, 3 * z_ - d_], maxsteps=200, extraprec=200)
        if any(abs(mp.im(r)) > mp.mpf(10) ** -30 for r in rs):
            return 'none', None, D
        roots[t] = [mp.re(r) for r in rs]
    pos = {j: i for i, j in enumerate(L.J)}
    orders = [list(itertools.permutations(range(3))) for _ in tvals]
    for combo in itertools.product(*orders):
        vals = [None] * L.n
        for t, perm in zip(tvals, combo):
            for k, j in enumerate(Jt[t]):
                vals[pos[j]] = roots[t][perm[k]]
        y = Einv.dot(np.array([float(x) for x in vals])) * D
        if np.all(np.abs(y - np.round(y)) < 1e-6):
            ym = L.Einv * mp.matrix(vals)
            yy = [ym[i] * D for i in range(L.n)]
            if all(abs(x - mp.nint(x)) < mp.mpf(10) ** -25 for x in yy):
                Y = tuple(Fraction(int(mp.nint(x)), D) for x in yy)
                return ('integral' if D == 1 else 'rational'), Y, D
    return 'none', None, D


def third_point(cs, P, Q, e):
    """cs: coefficients f0..f4 of F (K_1 elements as Fraction lists); P, Q = (z, m) K_1 elements; e = +-2.
    Third finite point of the parabola m = e z^2 + b z + c through P and Q (tangent at P if P == Q), or None."""
    E = B.K((e, 0, 0))
    z1, m1 = P; z2, m2 = Q
    if P == Q:
        dF = B.add(B.add(cs[1], B.sc(2, B.mul(cs[2], z1))), B.add(B.sc(3, B.mul(cs[3], B.mul(z1, z1))),
                                                                     B.sc(4, B.mul(cs[4], B.mul(z1, B.mul(z1, z1))))))
        mp_ = B.mul(dF, B.inv(B.sc(6, m1)))
        b = B.sub(mp_, B.sc(2, B.mul(E, z1)))
    else:
        b = B.mul(B.sub(B.sub(m1, B.mul(E, B.mul(z1, z1))), B.sub(m2, B.mul(E, B.mul(z2, z2)))), B.inv(B.sub(z1, z2)))
    c = B.sub(B.sub(m1, B.mul(E, B.mul(z1, z1))), B.mul(b, z1))
    G3 = B.sub(B.sc(Fraction(1, 3), cs[3]), B.sc(2, B.mul(E, b)))
    G2 = B.sub(B.sub(B.sc(Fraction(1, 3), cs[2]), B.mul(b, b)), B.sc(2, B.mul(E, c)))
    if all(x == 0 for x in G3):
        return None
    z3 = B.sub(B.sub(B.sc(-1, B.mul(G2, B.inv(G3))), z1), z2)
    m3 = B.add(B.add(B.mul(E, B.mul(z3, z3)), B.mul(b, z3)), c)
    return z3, m3


def rfmt(r):
    r = complex(r)
    if abs(r.imag) < 1e-9:
        return str(int(round(r.real))) if abs(r.real - round(r.real)) < 1e-9 else '%.6f' % r.real
    return '%.6f%+.6fi' % (r.real, r.imag)


def q1(x):
    return B.K((x, 0, 0))


def qval(a):
    return B.basis(a)[0]


# ------------------------------------------------------------------ main
def main():
    say('# Session 164 part 1: level 1, CE1 in the fibres C_delta (session164a.py)'); say()
    rows = []
    with open(os.path.join(HERE, 'session153a_v1.txt'), encoding='utf-8') as f:
        for line in f:
            m = re.match(r'^\| (\d+), (\d+) \| (\d+) \| \[(-?\d+), (-?\d+), (-?\d+)\]', line)
            if m:
                rows.append(((int(m.group(1)), int(m.group(2))), int(m.group(3)),
                             (int(m.group(4)), int(m.group(5)), int(m.group(6)))))
    say('## 1. Gate on the %d rows of session153a_v1.txt' % len(rows)); say()
    bad = defaultdict(int)
    table = []
    for pr, y, Zc in rows:
        D = lev1_data(Zc)
        bad['twin'] += not (sp.isprime(abs(D['Nm'])) and sp.isprime(abs(D['Np'])) and abs(abs(D['Nm']) - abs(D['Np'])) == 2)
        bad['sigma'] += D['sig'] != 1
        z0, dl = D['z0'], D['delta']
        sols = ce1(z0, D['g'])
        okce = False; rec = None
        for dd, b, eps in sols:
            Nb = wnorm(b); A1, A2 = Avals(b)
            if (3 * Nb * dd - dl) % dd ** 3 == 0:
                Aa = (3 * Nb * dd - dl) // dd ** 3
                if Aa in (A1, A2):
                    okce = True; rec = (dd, b, eps, Nb, Aa); break
        bad['ce1'] += not okce
        if okce:
            dd, b, eps, Nb, Aa = rec
            bad['cr1N3'] += Aa * z0 ** 3 - 3 * Nb ** 3 * z0 + Nb ** 3 * dl != 0
        bad['n'] += wnorm(D['g']) != z0 ** 2
        bad['q'] += D['q'] != dl + 2 * z0 ** 3 - 3 * z0
        bad['F'] += 3 * D['m'] ** 2 != 12 * z0 ** 4 - 4 * dl * z0 ** 3 - 9 * z0 ** 2 + 6 * dl * z0 - dl ** 2
        table.append((pr, y, Zc, D, rec))
    say('| check | rows failing |'); say('|---|---|')
    for k, lab in (('twin', 'members a twin pair'), ('sigma', 'sigma = 1'),
                   ('ce1', 'z0 = d N(beta), g = d eps beta^2, -delta = A d^3 - 3 N(beta) d, A = (a + b)^2 or 3(a - b)^2'),
                   ('cr1N3', 'z0 is a root of A z^3 - 3 N^3 z + N^3 delta'), ('n', 'n = z0^2'),
                   ('q', 'q = delta + 2 z0^3 - 3 z0'), ('F', '3 m^2 = F(z0) = 12 z^4 - 4 delta z^3 - 9 z^2 + 6 delta z - delta^2')):
        say('| %s | %d |' % (lab, bad[k]))
    say()
    say('| pair | y | Z | z0 | delta | m | d | beta | eps | N(beta) | A |'); say('|---|---|---|---|---|---|---|---|---|---|---|')
    for pr, y, Zc, D, rec in table:
        dd, b, eps, Nb, Aa = rec
        say('| %s | %d | %s | %d | %d | %d | %d | %s | %s | %d | %d |' % (pr, y, Zc, D['z0'], D['delta'], D['m'], dd, wfmt(b),
                                                                     UNAME[eps], Nb, Aa))
    say()
    byd = defaultdict(set)
    for pr, y, Zc, D, rec in table:
        byd[(tuple(sorted(pr)), D['delta'])].add(D['z0'])
    say('- z0 values per (pair, delta) on file: ' + '; '.join('%s, %d: %s' % (k[0], k[1], sorted(v)) for k, v in sorted(byd.items())))
    say()

    # ---------------- the fibre over delta = +-18 completed through the closed form
    for dl in (18, -18):
        say('## 2. The fibre over delta = %d completed through the closed form (N(beta) <= %d, beta primitive, 3 not | N(beta))' % (dl, BOUND))
        say()
        divs = [s * d for d in sp.divisors(abs(dl)) for s in (1, -1)]
        found = {}
        R = int(math.isqrt(4 * BOUND // 3)) + 2
        for x in range(-R, R + 1):
            for yv in range(-R, R + 1):
                b = (x, yv)
                Nb = wnorm(b)
                if Nb == 0 or Nb > BOUND or Nb % 3 == 0 or not primitive(b):
                    continue
                A1, A2 = Avals(b)
                for Aa in set((A1, A2)):
                    for dd in divs:
                        if Aa * dd ** 3 - 3 * Nb * dd + dl == 0:
                            b2 = wmul(b, b)
                            for eps in UNITS:
                                g = wmul((dd * eps[0], dd * eps[1]), b2)
                                Zc = (dd * Nb, g[0], g[1])
                                Dd = lev1_data(Zc)
                                if Dd['delta'] == dl and Dd['sig'] == 1 and Zc not in found:
                                    found[Zc] = (dd, b, eps, Nb, Aa, Dd)
        say('| Z | z0 | m | members | d | beta | eps | N(beta) | A | gamma = gbar / z0 | w = u / z0^3 |')
        say('|---|---|---|---|---|---|---|---|---|---|---|')
        for Zc, (dd, b, eps, Nb, Aa, Dd) in sorted(found.items(), key=lambda t: (t[0][0], t[0])):
            gb = wconj(Dd['g'])
            gam = '(%s)/%d' % (wfmt(gb), Dd['z0'])
            w = '(%s)/%d' % (wfmt(Dd['u']), Dd['z0'] ** 3)
            say('| %s | %d | %d | %d, %d | %d | %s | %s | %d | %d | %s | %s |' % (
                Zc, Dd['z0'], Dd['m'], Dd['Nm'], Dd['Np'], dd, wfmt(b), UNAME[eps], Nb, Aa, gam, w))
        zs = sorted(set(Dd['z0'] for (_, _, _, _, _, Dd) in found.values()))
        say(); say('- %d points (Z), %d points of E (z0, m), z0 values %s.' % (
            len(found), len(set((Dd['z0'], Dd['m']) for (_, _, _, _, _, Dd) in found.values())), zs))
        say()
        # ---------------- the rulings
        say('### Rulings over delta = %d: the line d Z_beta meets the fibre in the roots of A d^3 - 3 N d + delta = 0' % dl)
        say()
        say('| N(beta) | A | roots d | integral roots | sum of roots | points on file or found (z0, m) | one gamma on the integral points | one w |')
        say('|---|---|---|---|---|---|---|---|')
        lines = defaultdict(list)
        for Zc, (dd, b, eps, Nb, Aa, Dd) in found.items():
            key = tuple(Fraction(c, dd) for c in Zc)
            lines[key].append((dd, Nb, Aa, Dd))
        for key, pts in sorted(lines.items(), key=lambda t: (t[1][0][1], t[1][0][2], t[0])):
            Nb, Aa = pts[0][1], pts[0][2]
            rs = sp.Poly(Aa * sp.Symbol('d') ** 3 - 3 * Nb * sp.Symbol('d') + dl, sp.Symbol('d')).nroots(n=20)
            ints = sorted(int(r) for r in sp.Poly(Aa * sp.Symbol('d') ** 3 - 3 * Nb * sp.Symbol('d') + dl).ground_roots())
            gams = set(); ws = set()
            for dd, _, _, Dd in pts:
                gb = wconj(Dd['g'])
                gams.add((Fraction(gb[0], Dd['z0']), Fraction(gb[1], Dd['z0'])))
                ws.add((Fraction(Dd['u'][0], Dd['z0'] ** 3), Fraction(Dd['u'][1], Dd['z0'] ** 3)))
            say('| %d | %d | %s | %s | %s | %s | %s | %s |' % (
                Nb, Aa, ', '.join(rfmt(r) for r in rs),
                ints, rfmt(sum(rs)), ', '.join('(%d, %d)' % (Dd['z0'], Dd['m']) for _, _, _, Dd in sorted(pts, key=lambda t: t[0])),
                len(gams) == 1, len(ws) == 1))
        say()
        # ---------------- chords and tangents (CH1)
        say('### Chords and tangents over delta = %d (CH1): every pair of points of E, and every point doubled, e = +-2' % dl)
        say()
        cs, kap = B.Fpoly([Fraction(x) for x in A.k1_from_basis((1, 0, 0))], [Fraction(x) for x in A.k1_from_basis((dl, 0, 0))])
        Epts = sorted(set((Dd['z0'], Dd['m']) for (_, _, _, _, _, Dd) in found.values()))
        rul = {}
        for key, pts in lines.items():
            for dd, _, _, Dd in pts:
                rul[(Dd['z0'], Dd['m'])] = key
        Eset = set(Epts)
        say('| P_1 (z, m) | P_2 (z, m) | e | z_3 | m_3 | lift | lifted Y | P_3 in the completed fibre | same ruling as P_1, P_2 | P_3 the third point of that ruling |')
        say('|---|---|---|---|---|---|---|---|---|---|')
        score = defaultdict(int)
        for P, Q in itertools.combinations_with_replacement(Epts, 2):
            for e in (2, -2):
                r = third_point(cs, (q1(P[0]), q1(P[1])), (q1(Q[0]), q1(Q[1])), e)
                if r is None:
                    say('| %s | %s | %+d | at infinity | | | | | | |' % (P, Q, e)); continue
                z3, m3 = qval(r[0]), qval(r[1])
                st, Y, Dn = lift(1, (Fraction(1),), (Fraction(dl),), (z3,))
                score[st] += 1
                infib = (z3.denominator == 1 and m3.denominator == 1 and (int(z3), int(m3)) in Eset)
                if st == 'integral':
                    score['int_in_fibre'] += infib
                    Dd = lev1_data(tuple(int(x) for x in Y))
                    score['int_members_ok'] += (Dd['Nm'], Dd['Np']) == (1 - dl, 1 + dl)
                same = P != Q and rul.get(P) is not None and rul.get(P) == rul.get(Q)
                third = '-'
                if same:
                    key = rul[P]
                    others = [(Dd['z0'], Dd['m']) for _, _, _, Dd in lines[key] if (Dd['z0'], Dd['m']) not in (P, Q)]
                    third = str(z3.denominator == 1 and (int(z3), int(m3)) in others)
                    score['ruling_chords'] += 1; score['ruling_third'] += third == 'True'
                say('| %s | %s | %+d | %s | %s | %s | %s | %s | %s | %s |' % (
                    P, Q, e, z3, m3, st, tuple(str(x) for x in Y) if Y else '-', infib, same, third))
        say()
        say('- Scorecard over delta = %d: lifts %d integral + %d rational, %d with no lift; integral lifts in the completed fibre %d, '
            'with the members of the pair %d; chords through two points of one ruling %d, returning its third point %d.' % (
                dl, score['integral'], score['rational'], score['none'], score['int_in_fibre'], score['int_members_ok'],
                score['ruling_chords'], score['ruling_third']))
        say()
    with open(os.path.join(HERE, 'session164a_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
