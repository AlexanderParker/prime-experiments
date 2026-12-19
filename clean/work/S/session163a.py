# Session 163, line S: idea 26-i, the level-2 analog of the level-1 closed form (CE1, CR1).
# The 1918 level-2 twin rows of session152a_pts2.txt in the relative-norm coordinates K_2 -> K_1:
#   Z = z + gbar*zeta + g*zeta^-1  (zeta = zeta_27, z in O_1, g in Z[zeta_9]),
#   n = g gbar, u = gbar^3 zeta_9, q = u + ubar, m = (u - ubar)/sqrt(-3), 4n^3 - q^2 = 3m^2,
#   sigma = 1 + 3(z^2 - n), delta = z^3 + 3z - 3nz + q   (RN, S154), kappa = (sigma - 1)/3 = z^2 - n.
# Exact integer arithmetic in Z[zeta_27] = Z[x]/(x^18 + x^9 + 1) and Z[zeta_9] = Z[x]/(x^6 + x^3 + 1).
# Part 1 (this file): gate and the read on the two reading pairs (107, 109) and (269, 271).
# Usage: session163a.py   (writes session163a_out.txt)
import os, sys
from fractions import Fraction
from collections import defaultdict
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def fac(N):
    N = int(N)
    if N == 0:
        return '0'
    s = '-' if N < 0 else ''
    N = abs(N)
    if N == 1:
        return s + '1'
    return s + ' * '.join('%d^%d' % (p, e) if e > 1 else str(p) for p, e in sorted(sp.factorint(N).items()))


# ------------------------------------------------------------------ cyclotomic rings Z[zeta_M], M = 9, 27
class Cyc:
    def __init__(self, M):
        self.M = M; self.h = M // 3; self.d = 2 * self.h

    def red(self, c):
        c = list(c)
        for i in range(len(c) - 1, self.d - 1, -1):
            t = c[i]
            if t:
                c[i] = 0; c[i - self.h] -= t; c[i - self.d] -= t
        c = c[:self.d] + [0] * max(0, self.d - len(c))
        return c

    def mono(self, e, coef=1):
        c = [0] * self.M; c[e % self.M] += coef
        return self.red(c)

    def add(self, a, b):
        return [x + y for x, y in zip(a, b)]

    def sub(self, a, b):
        return [x - y for x, y in zip(a, b)]

    def scal(self, k, a):
        return [k * x for x in a]

    def mul(self, a, b):
        c = [0] * (2 * self.d)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y:
                        c[i + j] += x * y
        return self.red(c)

    def sub_pow(self, a, k):
        """the Galois map zeta -> zeta^k."""
        c = [0] * self.M
        for i, x in enumerate(a):
            if x:
                c[(i * k) % self.M] += x
        return self.red(c)

    def conj(self, a):
        return self.sub_pow(a, self.M - 1)

    def one(self):
        return self.mono(0)


R27, R9 = Cyc(27), Cyc(9)
GAL1 = (1, 2, 4)  # Gal(K_1/Q) acting on Z[zeta_9] (with conj, all of (Z/9)*)


def k2_elem(Zc):
    """Z in basis 1, c_1 .. c_8 (N = 27) as an element of Z[zeta_27]."""
    e = R27.mono(0, Zc[0])
    for k in range(1, 9):
        if Zc[k]:
            e = R27.add(e, R27.add(R27.mono(k, Zc[k]), R27.mono(-k, Zc[k])))
    return e


def up9(a):
    """Z[zeta_9] -> Z[zeta_27], zeta_9 = zeta_27^3."""
    c = [0] * 27
    for i, x in enumerate(a):
        c[3 * i] += x
    return R27.red(c)


def down9(a):
    assert all(a[i] == 0 for i in range(18) if i % 3), a
    return [a[3 * i] for i in range(6)]


def k1_from_basis(t):
    """(t0, t1, t2) in basis 1, c_1, c_2 of K_1 (N = 9) as an element of Z[zeta_9]."""
    e = R9.mono(0, t[0])
    for k in (1, 2):
        if t[k]:
            e = R9.add(e, R9.add(R9.mono(k, t[k]), R9.mono(-k, t[k])))
    return e


def k1_basis(a):
    """element of Z[zeta_9] fixed by conj -> (a0, a1, a2) in basis 1, c_1, c_2 (exact; asserted)."""
    a0, a1, a2 = a[0], -a[5], -a[4]
    assert k1_from_basis((a0, a1, a2)) == list(a), a
    return (a0, a1, a2)


def k1_basis_q(a):
    """the same for rational coefficients."""
    a0, a1, a2 = a[0], -a[5], -a[4]
    chk = [a0, a1 - a2, a2 - a1, 0, -a2, -a1]
    assert chk == list(a), a
    return (a0, a1, a2)


def N1(a):
    """norm K_1 -> Q of an element of Z[zeta_9] fixed by conj."""
    p = R9.mul(R9.mul(a, R9.sub_pow(a, 2)), R9.sub_pow(a, 4))
    assert all(x == 0 for x in p[1:]), p
    return p[0]


def adj1(a):
    """a# = product of the two other conjugates."""
    return R9.mul(R9.sub_pow(a, 2), R9.sub_pow(a, 4))


def Tr1(a):
    s = R9.add(R9.add(a, R9.sub_pow(a, 2)), R9.sub_pow(a, 4))
    assert all(x == 0 for x in s[1:]), s
    return s[0]


def is_unit(a):
    return abs(N1(a)) == 1


SQRTM3 = R9.add(R9.mono(0, 1), R9.mono(3, 2))  # 1 + 2 omega


def coords_of_row(Zc):
    """exact relative-norm coordinates of a level-2 point."""
    Z = k2_elem(Zc)
    z9 = k1_from_basis((Zc[0], Zc[3], Zc[6]))
    g = R9.add(R9.add(R9.mono(0, Zc[1]), R9.mono(1, Zc[2])), R9.add(R9.mono(-1, Zc[4]), R9.mono(2, Zc[5])))
    g = R9.add(g, R9.add(R9.mono(-2, Zc[7]), R9.mono(3, Zc[8])))
    gb = R9.conj(g)
    # check Z = z + gbar zeta + g zeta^-1
    rec = R27.add(up9(z9), R27.add(R27.mul(up9(gb), R27.mono(1)), R27.mul(up9(g), R27.mono(-1))))
    okZ = rec == Z
    n = R9.mul(g, gb)
    u = R9.mul(R9.mul(R9.mul(gb, gb), gb), R9.mono(1))
    ub = R9.conj(u)
    q = R9.add(u, ub)
    mm = R9.mul(R9.sub(u, ub), SQRTM3)  # = -3 m
    m = [Fraction(-x, 3) for x in mm]
    # relative norms
    one = R27.one()
    def rnorm(w):
        t1 = R27.sub_pow(w, 10); t2 = R27.sub_pow(w, 19)
        return down9(R27.mul(R27.mul(w, t1), t2))
    a = rnorm(R27.sub(one, Z)); b = rnorm(R27.add(one, Z))
    two_s = R9.add(a, b); two_d = R9.sub(b, a)
    assert all(x % 2 == 0 for x in two_s + two_d)
    sig = [x // 2 for x in two_s]; dl = [x // 2 for x in two_d]
    # RN: sigma = 1 + 3(z^2 - n), delta = z^3 + 3z - 3nz + q
    z2 = R9.mul(z9, z9)
    sigRN = R9.add(R9.one(), R9.scal(3, R9.sub(z2, n)))
    dlRN = R9.add(R9.add(R9.mul(z2, z9), R9.scal(3, z9)), R9.sub(q, R9.scal(3, R9.mul(n, z9))))
    okRN = sigRN == sig and dlRN == dl
    # 4n^3 - q^2 = 3 m^2
    lhs = R9.sub(R9.scal(4, R9.mul(R9.mul(n, n), n)), R9.mul(q, q))
    mq = qmul9(m, m)
    okM = [Fraction(x) for x in lhs] == [3 * x for x in mq]
    # A_2 in (sigma, delta): N_1(sigma) + Tr_1(sigma delta#) = 1; members N_2(1 -+ Z) = 1 -+ (Tr_1(sigma# delta) + N_1(delta))
    Ns = N1(sig); Nd = N1(dl)
    t1 = Tr1(R9.mul(sig, adj1(dl))); t2 = Tr1(R9.mul(adj1(sig), dl))
    okA2 = Ns + t1 == 1
    m_minus, m_plus = N1(a), N1(b)
    okMem = m_minus == 1 - (t2 + Nd) and m_plus == 1 + (t2 + Nd)
    return dict(Z=Zc, z=k1_basis(z9), z9=z9, g=g, n=k1_basis(n), n9=n, q=k1_basis(q), q9=q,
                m=k1_basis_q(m), sig=k1_basis(sig), dl=k1_basis(dl), sig9=sig, dl9=dl, Ns=Ns, Nd=Nd,
                a=k1_basis(a), b=k1_basis(b), Nm=m_minus, Np=m_plus,
                ok=dict(Z=okZ, RN=okRN, M=okM, A2=okA2, mem=okMem))


def qmul9(a, b):
    c = [Fraction(0)] * 12
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    c[i + j] += x * y
    for i in range(11, 5, -1):
        t = c[i]
        if t:
            c[i] = 0; c[i - 3] -= t; c[i - 6] -= t
    return c[:6]


def gfmt(g):
    """g in Z[zeta_9] as a polynomial in zeta = zeta_9."""
    parts = []
    for i, x in enumerate(g):
        if x:
            parts.append('%d%s' % (x, '' if i == 0 else ('z' if i == 1 else 'z^%d' % i)))
    return ' + '.join(parts) if parts else '0'


def tfmt(t):
    return '(%s)' % ', '.join(str(x) for x in t)


def load_rows():
    rows = []
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            A, B = a[0], a[1]
            p, q = sorted((abs(A), abs(B)))
            if p % 3 and q % 3:
                rows.append(((p, q), A, B, a[2:]))
    return rows


def main():
    say('# Session 163: idea 26-i, the relative-norm coordinates of the level-2 twin rows (session163a.py)'); say()
    rows = load_rows()
    say('Twin rows of session152a_pts2.txt (both members prime to 3): %d.' % len(rows)); say()
    D = []
    bad = defaultdict(int)
    for pr, A, B, Zc in rows:
        c = coords_of_row(Zc)
        assert c['Nm'] == A and c['Np'] == B, (pr, A, B, c['Nm'], c['Np'])
        for k, v in c['ok'].items():
            bad[k] += (not v)
        c['pair'] = pr
        D.append(c)
    say('## 1. Gate (all 1918 rows, exact)'); say()
    say('| check | rows failing |')
    say('|---|---|')
    say('| Z = z + gbar zeta + g zeta^-1 with z in O_1, g in Z[zeta_9] (integer coordinates) | %d |' % bad['Z'])
    say('| RN: sigma = 1 + 3(z^2 - n), delta = z^3 + 3z - 3nz + q, against (b +- a)/2 from the relative norms | %d |' % bad['RN'])
    say('| 4n^3 - q^2 = 3 m^2, m = (u - ubar)/sqrt(-3) in K_1 | %d |' % bad['M'])
    say('| A_2: N_1(sigma) + Tr_1(sigma delta#) = 1 | %d |' % bad['A2'])
    say('| members N_2(1 -+ Z) = 1 -+ (Tr_1(sigma# delta) + N_1(delta)) | %d |' % bad['mem'])
    nonint_m = sum(1 for c in D if any(Fraction(x).denominator != 1 for x in c['m']))
    say('| m has a denominator | %d rows (largest denominator %d) |' % (
        nonint_m, max(Fraction(x).denominator for c in D for x in c['m'])))
    sig1 = sum(1 for c in D if c['sig'] == (1, 0, 0))
    sigu = sum(1 for c in D if abs(c['Ns']) == 1)
    zrat = sum(1 for c in D if c['z'][1] == 0 and c['z'][2] == 0)
    s3 = sum(1 for c in D if all((x - (1 if i == 0 else 0)) % 3 == 0 for i, x in enumerate(c['sig'])))
    say(); say('- sigma = 1 mod 3 on %d rows; sigma = 1 on %d; sigma a unit on %d; z rational on %d.' % (s3, sig1, sigu, zrat))
    # per pair
    pairs = sorted(set(c['pair'] for c in D))
    say(); say('| pair | rows | distinct (sigma, delta) | (sigma, delta) with 1 / 2 / 3 / more distinct z | sigma = 1 rows | sigma unit rows | z rational rows |')
    say('|---|---|---|---|---|---|---|')
    tot = defaultdict(int)
    for pr in pairs:
        sub = [c for c in D if c['pair'] == pr]
        fib = defaultdict(set)
        for c in sub:
            fib[(c['sig'], c['dl'])].add(c['z'])
        mult = defaultdict(int)
        for k, zs in fib.items():
            mult[min(len(zs), 4)] += 1
            tot[min(len(zs), 4)] += 1
        say('| %s | %d | %d | %d / %d / %d / %d | %d | %d | %d |' % (
            pr, len(sub), len(fib), mult[1], mult[2], mult[3], mult[4],
            sum(1 for c in sub if c['sig'] == (1, 0, 0)), sum(1 for c in sub if abs(c['Ns']) == 1),
            sum(1 for c in sub if c['z'][1] == 0 and c['z'][2] == 0)))
    allfib = defaultdict(set)
    for c in D:
        allfib[(c['pair'], c['sig'], c['dl'])].add(c['z'])
    say(); say('- All pairs: %d distinct (sigma, delta); with 1 / 2 / 3 / more distinct z: %d / %d / %d / %d.' % (
        len(allfib), tot[1], tot[2], tot[3], tot[4]))
    # the manager's instances
    for sg, dl in (((-17, 6, 21), (-8, 3, 7)), ((-17, -24, -12), (-19, -14, -11))):
        zs = sorted(allfib.get(((107, 109), sg, dl), set()))
        sub = [c for c in D if c['sig'] == sg and c['dl'] == dl]
        say('- Instance sigma = %s, delta = %s: N_1(sigma) = %s; distinct z: %s.' % (
            tfmt(sg), tfmt(dl), sub[0]['Ns'] if sub else '-', ', '.join(tfmt(z) for z in zs)))
    say()

    # ---------------- the read
    say('## 2. The read: the rows of (107, 109) and (269, 271)'); say()
    say('Per distinct (sigma, delta): sigma, delta, N_1(sigma), N_1(delta) factored, kappa = (sigma - 1)/3. Per distinct z '
        'over it: z, n = g gbar, q, g (a polynomial in zeta = zeta_9; integer coefficients in this coordinate, no '
        'denominators), m. K_1 coordinates in the basis 1, c_1, c_2 of level 1 (= 1, c_3, c_6 of level 2).'); say()
    for pr in ((107, 109), (269, 271)):
        sub = [c for c in D if c['pair'] == pr]
        fib = defaultdict(list)
        for c in sub:
            fib[(c['sig'], c['dl'])].append(c)
        say('### pair %s: %d rows, %d distinct (sigma, delta)' % (pr, len(sub), len(fib))); say()
        say('| # | sigma | delta | N_1(sigma) | N_1(delta) | kappa | rows | z | n | q | g | m |')
        say('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for i, (k, cs) in enumerate(sorted(fib.items(), key=lambda t: (abs(t[1][0]['Ns']), t[0]))):
            sg, dl = k
            kap = tuple((x - (1 if j == 0 else 0)) // 3 for j, x in enumerate(sg))
            byz = {}
            for c in cs:
                byz.setdefault(c['z'], c)
            first = True
            for zz, c in sorted(byz.items()):
                if first:
                    say('| %d | %s | %s | %s | %s | %s | %d | %s | %s | %s | %s | %s |' % (
                        i + 1, tfmt(sg), tfmt(dl), fac(c['Ns']), fac(c['Nd']), tfmt(kap), len(cs), tfmt(zz), tfmt(c['n']),
                        tfmt(c['q']), gfmt(c['g']), tfmt(tuple(str(x) for x in c['m']))))
                    first = False
                else:
                    say('|  |  |  |  |  |  |  | %s | %s | %s | %s | %s |' % (
                        tfmt(zz), tfmt(c['n']), tfmt(c['q']), gfmt(c['g']), tfmt(tuple(str(x) for x in c['m']))))
        say()
    with open(os.path.join(HERE, 'session163a_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
