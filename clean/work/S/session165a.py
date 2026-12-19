"""Session 165 part 1: the gate, the classes of w = u/ubar, and idea 39-i(i) on the reading pairs and at level 1.

Run: uv run --no-project --with sympy --with mpmath --with python-flint python session165a.py
Output: session165a_out.txt (paths relative to this script).
Also used as a module by session165b.py and session165c.py.
"""
import os, sys, itertools
from fractions import Fraction
from collections import defaultdict, Counter
import mpmath as mp
import sympy as sp
from flint import fmpz_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A

R9, R27 = A.R9, A.R27
mp.mp.dps = 60
OUT = []


def say(s=''):
    OUT.append(s); print(s)


# ---------------- K_1 inside Z[zeta_9]: elements as R9 lists (ints or Fractions)
def kb(t):
    return A.k1_from_basis(t)


def tb(a):
    """K_1 element (R9 list, int or Fraction) -> basis 1, c1, c2."""
    a0, a1, a2 = a[0], -a[5], -a[4]
    chk = [a0, a1 - a2, a2 - a1, 0, -a2, -a1]
    assert [Fraction(x) for x in chk] == [Fraction(x) for x in a], a
    return (a0, a1, a2)


def fm(a, b):
    return A.qmul9([Fraction(x) for x in a], [Fraction(x) for x in b])


def fadd(a, b):
    return [Fraction(x) + Fraction(y) for x, y in zip(a, b)]


def fsub(a, b):
    return [Fraction(x) - Fraction(y) for x, y in zip(a, b)]


def fsc(k, a):
    return [Fraction(k) * Fraction(x) for x in a]


def conjF(a):
    c = [Fraction(0)] * 9
    for i, x in enumerate(a):
        c[(-i) % 9] += Fraction(x)
    return redF(c)


def subpowF(a, k):
    c = [Fraction(0)] * 9
    for i, x in enumerate(a):
        c[(i * k) % 9] += Fraction(x)
    return redF(c)


def redF(c):
    c = list(c)
    for i in range(len(c) - 1, 5, -1):
        t = c[i]
        if t:
            c[i] = 0; c[i - 3] -= t; c[i - 6] -= t
    return c[:6]


def N1F(a):
    p = fm(fm(a, subpowF(a, 2)), subpowF(a, 4))
    assert all(x == 0 for x in p[1:]), p
    return p[0]


def invK1(a):
    """inverse of a nonzero element of K_1 (R9 list)."""
    adj = fm(subpowF(a, 2), subpowF(a, 4))
    N = N1F(a)
    return [x / N for x in adj]


def invL(a):
    """inverse in Q(zeta_9): a^-1 = abar / (a abar), a abar in K_1."""
    ab = conjF(a)
    return fm(ab, invK1(fm(a, ab)))


OMEGA = R9.mono(3)
ZETA = R9.mono(1)
ZETAI = R9.mono(-1)


# ---------------- the quantities of a point
def wval(c):
    """w = u/ubar = u^2/n^3 as a tuple of Fractions in the power basis of Q(zeta_9)."""
    gb = R9.conj(c['g'])
    u = R9.mul(R9.mul(R9.mul(gb, gb), gb), ZETA)
    n = c['n9']
    num = R9.mul(u, u)
    adj = A.adj1(n)
    num = R9.mul(num, R9.mul(R9.mul(adj, adj), adj))
    den = A.N1(n) ** 3
    return tuple(Fraction(x, den) for x in num)


def worbit_key(w):
    best = None
    for j in (1, 2, 4, 5, 7, 8):
        v = tuple(subpowF(list(w), j))
        if best is None or v < best:
            best = v
    return best


def pt_key(pr, c):
    """(pair, sigma, delta, z) up to Gal(K_1/Q) and the mirror."""
    best = None
    for j in (1, 2, 4):
        s = tuple(R9.sub_pow(c['sig9'], j)); d = R9.sub_pow(c['dl9'], j); z = R9.sub_pow(c['z9'], j)
        for sgn in (1, -1):
            v = (pr, s, tuple(sgn * x for x in d), tuple(sgn * x for x in z))
            if best is None or v < best:
                best = v
    return best


def Phi(X, T, Bq, Qq):
    """X^3 - 3 B X T^2 - Q T^3 (all K_1 elements as R9 lists)."""
    X2 = fm(X, X); T2 = fm(T, T)
    return fsub(fsub(fm(X2, X), fsc(3, fm(Bq, fm(X, T2)))), fm(Qq, fm(T2, T)))


def plane_t(g, gref):
    """g = t gref omega^j with t real: return (t, j) or None."""
    r = fm(g, invL(gref))
    for j in range(3):
        tt = fm(r, R9.mono(-3 * j))
        if conjF(tt) == tt:
            return tt, j
    return None


# ---------------- polynomials over K_1 (coefficients R9 lists, index = degree)
def padd(p, q):
    n = max(len(p), len(q)); z = [0] * 6
    return [fadd(p[i] if i < len(p) else z, q[i] if i < len(q) else z) for i in range(n)]


def pmul(p, q):
    r = [[Fraction(0)] * 6 for _ in range(len(p) + len(q) - 1)]
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            r[i + j] = fadd(r[i + j], fm(x, y))
    return r


def psc(k9, p):
    return [fm(k9, x) for x in p]


def peval(p, z):
    acc = [Fraction(0)] * 6
    for cf in reversed(p):
        acc = fadd(fm(acc, z), cf)
    return acc


def pder(p):
    return [fsc(i, p[i]) for i in range(1, len(p))]


def poly39(sig9, dl9, z9):
    """P(z) = n0^3 q(z)^2 - q0^2 n(z)^3 for the image (sigma, delta) and z0."""
    kap = [Fraction(x - (1 if i == 0 else 0), 3) for i, x in enumerate(sig9)]
    one = [Fraction(1)] + [Fraction(0)] * 5
    zero = [Fraction(0)] * 6
    qz = [[Fraction(x) for x in dl9], fsc(-3, fadd(one, kap)), zero, fsc(2, one)]
    nz = [fsc(-1, kap), zero, one]
    z0 = [Fraction(x) for x in z9]
    n0 = peval(nz, z0); q0 = peval(qz, z0)
    P = padd(psc(fm(fm(n0, n0), n0), pmul(qz, qz)), psc(fsc(-1, fm(q0, q0)), pmul(pmul(nz, nz), nz)))
    return P, qz, nz, kap


def normpoly(P):
    """prod over Gal(K_1/Q) of the conjugate polynomials: a polynomial over Q."""
    Ps = [[subpowF(c, j) for c in P] for j in (1, 2, 4)]
    R = pmul(pmul(Ps[0], Ps[1]), Ps[2])
    out = []
    for c in R:
        assert all(x == 0 for x in c[1:]), c
        out.append(c[0])
    return out


EMB = {k: (2 * mp.cos(2 * mp.pi * k / 9), 2 * mp.cos(4 * mp.pi * k / 9)) for k in (1, 2, 4)}
VM = mp.matrix([[1, EMB[k][0], EMB[k][1]] for k in (1, 2, 4)])
VMI = VM ** -1


def k1_roots(P):
    """all roots of P in K_1, as (basis tuple of Fractions, multiplicity)."""
    R = normpoly(P)
    den = 1
    for x in R:
        den = den * Fraction(x).denominator // __import__('math').gcd(den, Fraction(x).denominator)
    Ri = [int(x * den) for x in R]
    while Ri and Ri[-1] == 0:
        Ri.pop()
    fp = fmpz_poly(Ri)
    _, facs = fp.factor()
    cands = set()
    for h, e in facs:
        d = h.degree()
        hc = [int(x) for x in h.coeffs()]
        if d == 1:
            cands.add((Fraction(-hc[0], hc[1]), Fraction(0), Fraction(0)))
        elif d == 3:
            L = hc[-1]
            rts = mp.polyroots([mp.mpf(x) for x in reversed(hc)], maxsteps=200, extraprec=200)
            if any(abs(mp.im(r)) > mp.mpf(10) ** -30 for r in rts):
                continue
            rts = [mp.re(r) for r in rts]
            for perm in itertools.permutations(rts):
                co = VMI * mp.matrix(list(perm))
                La = [L * co[i] for i in range(3)]
                if all(abs(x - mp.nint(x)) < mp.mpf(10) ** -20 for x in La):
                    cands.add(tuple(Fraction(int(mp.nint(x)), L) for x in La))
    roots = []
    for t in cands:
        z = kb_frac(t)
        if all(x == 0 for x in peval(P, z)):
            m = 0; Q = P
            while Q and all(x == 0 for x in peval(Q, z)):
                m += 1; Q = pder(Q)
            roots.append((t, m))
    return sorted(roots)


def kb_frac(t):
    a0, a1, a2 = [Fraction(x) for x in t]
    return [a0, a1 - a2, a2 - a1, Fraction(0), -a2, -a1]


def isint(t):
    return all(Fraction(x).denominator == 1 for x in t)


def ffmt(t):
    return '(%s)' % ', '.join(str(x) for x in t)


def prl_point(P_qz, P_nz, Bq, Qq, gref, z):
    """PRL: t_1 = B q(z) / (Q n(z)); returns (t, g, Z coords) or None."""
    qz = peval(P_qz, z); nz = peval(P_nz, z)
    if all(x == 0 for x in nz):
        return None
    t = fm(fm(Bq, qz), invK1(fm(Qq, nz)))
    g = fm(t, gref)
    return t, g


def Zcoords(z, g):
    """KCI inverse: (z, g) -> Z in basis 1, c_1 .. c_8 of level 2 (Fractions)."""
    zt = tb(z)
    c = list(g)
    Z1, Z8, Z7, Z4 = c[0], c[3], -c[4], -c[5]
    Z2, Z5 = c[1] - c[4], c[2] - c[5]
    return (zt[0], Z1, Z2, zt[1], Z4, Z5, zt[2], Z7, Z8)


# ---------------- primitive beta of a class
_PR = {}


def o1_primes(p):
    if p in _PR:
        return _PR[p]
    if p == 3:
        res = [kb((2, -1, 0))]
    elif p % 9 in (1, 8):
        res = None
        rng = range(-9, 10)
        for t in itertools.product(rng, rng, rng):
            e = kb(t)
            if any(t) and abs(A.N1(e)) == p:
                res = [e, R9.sub_pow(e, 2), R9.sub_pow(e, 4)]
                break
        assert res is not None, p
    else:
        res = [R9.mono(0, p)]
    _PR[p] = res
    return res


def primitive(g):
    """remove the K_1-content of g in Z[zeta_9] (O_1 has class number 1)."""
    g = list(g)
    changed = True
    while changed:
        changed = False
        N = A.N1(R9.mul(g, R9.conj(g)))
        for p in sp.factorint(abs(N)):
            for pi in o1_primes(p):
                Np = A.N1(pi); adj = A.adj1(pi)
                h = R9.mul(g, adj)
                if all(x % Np == 0 for x in h):
                    g = [x // Np for x in h]; changed = True
                    break
            if changed:
                break
    return g


def main():
    say('# Session 165 part 1: the gate, the classes of w, idea 39-i(i) on the reading pairs (session165a.py)'); say()
    reading = ((107, 109), (269, 271))
    rows = [(pr, Zc) for pr, Aa, Bb, Zc in A.load_rows() if pr in reading]
    data = []
    for pr, Zc in rows:
        c = A.coords_of_row(Zc)
        assert all(c['ok'].values())
        data.append((pr, c))
    say('Reading rows: %d.' % len(data)); say()

    # ---------------- 1. classes of w and PLN on every row
    say('## 1. The values of w and PLN on every reading row'); say()
    byw = defaultdict(list)
    for pr, c in data:
        byw[wval(c)].append((pr, c))
    say('- Exact values of w on the reading rows: %d.' % len(byw))
    fails = Counter()
    for w, lst in byw.items():
        pr0, c0 = lst[0]
        Bq = [Fraction(x) for x in c0['n9']]; Qq = [Fraction(x) for x in c0['q9']]
        for pr, c in lst:
            r = plane_t(c['g'], c0['g'])
            if r is None:
                fails['g = t beta omega^j'] += 1; continue
            t, j = r
            z = [Fraction(x) for x in c['z9']]
            one = [Fraction(1)] + [Fraction(0)] * 5
            a = Phi(fsub(one, z), t, Bq, Qq)
            b = Phi(fadd(one, z), fsc(-1, t), Bq, Qq)
            if a != [Fraction(x) for x in kb(c['a'])]:
                fails['a = Phi(1 - z, t)'] += 1
            if b != [Fraction(x) for x in kb(c['b'])]:
                fails['b = Phi(1 + z, -t)'] += 1
            kap = fsub(fm(z, z), fm(Bq, fm(t, t)))
            if fsc(3, kap) != fsub([Fraction(x) for x in c['sig9']], one):
                fails['kappa = z^2 - B t^2'] += 1
    for k in ('g = t beta omega^j', 'a = Phi(1 - z, t)', 'b = Phi(1 + z, -t)', 'kappa = z^2 - B t^2'):
        say('- Against the first row with the same w, %s: failures %d.' % (k, fails[k]))
    say()
    # Galois classes
    cls = defaultdict(list)
    for w, lst in byw.items():
        cls[worbit_key(w)].extend(lst)
    say('- Classes of w up to Gal(Q(zeta_9)/Q): %d.' % len(cls))
    pts_of = {}
    for k, lst in cls.items():
        pts_of[k] = set(pt_key(pr, c) for pr, c in lst)
    hist = Counter(len(v) for v in pts_of.values())
    say('- Points (pair, image, z) up to Galois and the mirror, per class: %s (points: classes).' %
        ', '.join('%d: %d' % (k, hist[k]) for k in sorted(hist)))
    multi = [k for k in cls if len(pts_of[k]) > 1]
    both = [k for k in multi if len(set(p[0] for p in pts_of[k])) == 2]
    say('- Classes with more than one point: %d; of them holding both reading pairs: %d.' % (len(multi), len(both)))
    say()

    # ---------------- 2. the nine planes g = t zeta_9^k
    say('## 2. The class w = a primitive 9th root of unity: the nine planes g = t zeta_9^k'); say()
    byk = defaultdict(list)
    for pr, c in data:
        for k in range(9):
            tt = fm(c['g'], R9.mono(-k))
            if conjF(tt) == tt:
                byk[k].append((pr, c, tt)); break
    say('| k | rows | w |')
    say('|---|---|---|')
    for k in range(9):
        ws = set(wval(c) for pr, c, tt in byk[k])
        wtxt = ', '.join('zeta_9^%d' % m for m in range(9) for w in ws if list(w) == [Fraction(x) for x in R9.mono(m)])
        say('| %d | %d | %s |' % (k, len(byk[k]), wtxt or ('%d values' % len(ws))))
    say()
    nine = [(pr, c) for k in range(9) for pr, c, tt in byk[k]]
    imgz = defaultdict(set)
    for pr, c in nine:
        imgz[pr].add((tuple(c['sig9']), tuple(c['dl9']), tuple(c['z9'])))
    say('- Points (image, z): %s.' % ', '.join('%d of %s' % (len(v), pr) for pr, v in sorted(imgz.items())))
    keys = set(pt_key(pr, c) for pr, c in nine)
    say('- Up to Galois and the mirror: %d points over %d images.' % (len(keys), len(set((k[0], k[1], k[2]) for k in keys))))
    say()
    say('The unit plane (k = 0, g = t real), every row:'); say()
    say('| pair | Z | z | t | sigma | delta | members |')
    say('|---|---|---|---|---|---|---|')
    for pr, c, tt in byk[0]:
        say('| %s | %s | %s | %s | %s | %s | %d, %d |' % (pr, A.tfmt(c['Z']), A.tfmt(c['z']), ffmt(tb(tt)),
                                                    A.tfmt(c['sig']), A.tfmt(c['dl']), c['Nm'], c['Np']))
    say()

    # ---------------- 3. the columns X / theta_2
    say('## 3. The columns X / theta_2'); say()
    col = (-1, 0, 1, 0, -1, 0, 1, 0, -1)
    th2 = A.k2_elem((0, 1, 0, 0, 0, 0, 0, 0, 0))
    prod = R27.mul(A.k2_elem(col), th2)
    say('- (-1, 0, 1, 0, -1, 0, 1, 0, -1) * theta_2 = 1: %s.' % (prod == R27.one()))
    th1 = kb((0, 1, 0))
    for X in (3, 5, 7):
        c = A.coords_of_row(tuple(X * x for x in col))
        t = fm(c['g'], R9.mono(-1))
        TX = X ** 3 - 3 * X; TTX = TX ** 3 - 3 * TX
        tt = tb(t)
        say('- X = %d: z = %s, g = t zeta_9 with t = %s (X / theta_1: %s), z = -t: %s, sigma = %s, w = zeta_9^5: %s, '
            'members %d, %d, T(T(X)) = %d.' % (
                X, A.tfmt(c['z']), ffmt(tt), fm(t, th1) == [Fraction(X)] + [Fraction(0)] * 5,
                tuple(c['z']) == tuple(-x for x in tt), A.tfmt(c['sig']),
                list(wval(c)) == [Fraction(x) for x in R9.mono(5)], c['Nm'], c['Np'], TTX))
    say()

    # ---------------- 4. idea 39-i(i) at level 1
    say('## 4. Idea 39-i(i) at level 1: (17, 19), delta = 18'); say()
    zs = sp.symbols('z')
    dl = 18
    for z0 in (-21, -3, -2, 7, 14):
        q0 = dl + 2 * z0 ** 3 - 3 * z0
        Pz = sp.expand(z0 ** 6 * (dl + 2 * zs ** 3 - 3 * zs) ** 2 - q0 ** 2 * zs ** 6)
        fl = sp.factor_list(Pz)
        rr = sorted(set(r for r in sp.roots(sp.Poly(Pz, zs), filter='Q').keys()))
        say('- z_0 = %d: P = %s; rational roots %s.' % (z0, ' * '.join('(%s)^%d' % (f, e) if e > 1 else '(%s)' % f
                                                                       for f, e in fl[1]), rr))
    say('- The mirror ruling of (N, A) = (7, 3): 1369 d^3 - 21 d + 18 has rational roots %s.' %
        sorted(sp.roots(sp.Poly(1369 * zs ** 3 - 21 * zs + 18, zs), filter='Q').keys()))
    say()

    # ---------------- 5. idea 39-i(i) on the reading pairs
    say('## 5. Idea 39-i(i) on the reading pairs (reproducing the manager\'s record)'); say()
    run39(data, reading, say)

    # ---------------- 6. the classes with more than one point
    say('## 6. The classes with more than one point'); say()
    say('| class | points (Galois, mirror) | pairs | beta (primitive, power basis of zeta_9) | B = beta betabar | N_1(B) | '
        'w in mu_9 |')
    say('|---|---|---|---|---|---|---|')
    rowsout = []
    units = [kb(t) for t in itertools.product(range(-4, 5), repeat=3) if any(t) and abs(A.N1(kb(t))) == 1]
    pdetail = []
    for k in multi:
        lst = cls[k]
        ref = min(lst, key=lambda pc: (abs(A.N1(pc[1]['n9'])), tuple(pc[1]['g'])))[1]
        beta = primitive(ref['g'])
        def t2(b):
            Bb = R9.mul(b, R9.conj(b))
            return sum(float(sum(x * complex(mp.exp(2j * mp.pi * kk * i / 9)) for i, x in enumerate(Bb)).real) ** 2
                       for kk in (1, 2, 4))
        better = True
        while better:
            better = False
            for e in units:
                b2 = R9.mul(beta, e)
                if t2(b2) < t2(beta) - 1e-9:
                    beta = b2; better = True; break
        cand = [R9.scal(s, R9.mul(beta, R9.mono(m))) for m in (0, 3, 6) for s in (1, -1)]
        beta = max(cand, key=lambda b: (b[0], tuple(b)))
        seen = set()
        for pr, c in sorted(lst, key=lambda pc: pc[0]):
            kk = pt_key(pr, c)
            if kk in seen:
                continue
            r = plane_t(c['g'], beta)
            if r is None:
                continue
            seen.add(kk)
            pdetail.append((len(pts_of[k]), k, pr, c, tb(r[0]), r[1], beta))
        for kk in pts_of[k] - seen:
            pdetail.append((len(pts_of[k]), k, kk[0], None, None, None, beta))
        Bq = R9.mul(beta, R9.conj(beta))
        NB = A.N1(Bq)
        prs = sorted(set(p[0] for p in pts_of[k]))
        wroot = any(list(wval(ref)) == [Fraction(x) for x in R9.mono(m)] for m in range(9))
        rowsout.append((len(pts_of[k]), prs, beta, tb(Bq), NB, wroot))
    for i, (npnt, prs, beta, Bt, NB, wroot) in enumerate(sorted(rowsout, key=lambda r: (-r[0], abs(r[4])))):
        say('| %d | %d | %s | %s | %s | %d | %s |' % (i + 1, npnt, ' '.join('%s' % (p,) for p in prs), A.gfmt(beta),
                                                     A.tfmt(Bt), NB, 'yes' if wroot else 'no'))
    say()
    say('The points of the multi-point classes in plane coordinates (one row per point up to Galois and the mirror; '
        'g = t beta omega^j, with beta of the table):'); say()
    say('| class beta | pair | z | t | j | sigma | delta | N_1(sigma) | members |')
    say('|---|---|---|---|---|---|---|---|---|')
    for npnt, k, pr, c, tt, j, beta in sorted(pdetail, key=lambda r: (-r[0], A.gfmt(r[6]), r[2])):
        if c is None:
            say('| %s | %s | no row of this point on the plane of beta itself | | | | | | |' % (A.gfmt(beta), pr)); continue
        say('| %s | %s | %s | %s | %d | %s | %s | %d | %d, %d |' % (A.gfmt(beta), pr, A.tfmt(c['z']), ffmt(tt), j,
                                                          A.tfmt(c['sig']), A.tfmt(c['dl']), c['Ns'], c['Nm'], c['Np']))
    say()
    with open(os.path.join(HERE, 'session165a_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


def run39(data, pairs, say, show_all=False):
    """idea 39-i(i): through every point (image, z_0), the roots in K_1 of P."""
    say('| pair | points tested | points with a second root in O_1 | points with a root in K_1 outside O_1 | '
        'z_0 a simple root |')
    say('|---|---|---|---|---|')
    details = []
    for pr in pairs:
        pts = {}
        for p, c in data:
            if p == pr:
                pts.setdefault((tuple(c['sig9']), tuple(c['dl9']), tuple(c['z9'])), c)
        n2 = 0; nq = 0; simple = 0
        for key, c in sorted(pts.items()):
            P, qz, nz, kap = poly39(c['sig9'], c['dl9'], c['z9'])
            roots = k1_roots(P)
            z0 = tuple(Fraction(x) for x in c['z'])
            m0 = [m for t, m in roots if tuple(t) == z0]
            assert m0, (pr, key)
            if m0[0] == 1:
                simple += 1
            others = [(t, m) for t, m in roots if tuple(t) != z0]
            oi = [(t, m) for t, m in others if isint(t)]
            oq = [(t, m) for t, m in others if not isint(t)]
            if oi:
                n2 += 1
            if oq:
                nq += 1
            if oi or oq:
                details.append((pr, c, oi, oq, qz, nz))
        say('| %s | %d | %d | %d | %d of %d |' % (pr, len(pts), n2, nq, simple, len(pts)))
    say()
    if details:
        say('Every second root in K_1, in full (PRL: t_1 = B q(z_1)/(Q n(z_1)), g_1 = t_1 g_0):'); say()
        for pr, c, oi, oq, qz, nz in details:
            Bq = [Fraction(x) for x in c['n9']]; Qq = [Fraction(x) for x in c['q9']]
            for t, m in oi + oq:
                z1 = kb_frac(t)
                r = prl_point(qz, nz, Bq, Qq, c['g'], z1)
                if r is None:
                    say('- %s, image sigma = %s, delta = %s, z_0 = %s: root z_1 = %s (multiplicity %d), n(z_1) = 0.' % (
                        pr, A.tfmt(c['sig']), A.tfmt(c['dl']), A.tfmt(c['z']), ffmt(t), m)); continue
                t1, g1 = r
                Zc = Zcoords(z1, g1)
                integ = all(Fraction(x).denominator == 1 for x in Zc)
                mem = ''
                if integ:
                    cc = A.coords_of_row(tuple(int(x) for x in Zc))
                    mem = ', members %d, %d, image kept: %s' % (cc['Nm'], cc['Np'], cc['sig'] == c['sig'] and cc['dl'] == c['dl'])
                say('- %s, image sigma = %s, delta = %s, z_0 = %s: root z_1 = %s (multiplicity %d, %s); t_1 = %s; Z_1 = %s; '
                    'in O_2: %s%s.' % (pr, A.tfmt(c['sig']), A.tfmt(c['dl']), A.tfmt(c['z']), ffmt(t), m,
                                       'in O_1' if isint(t) else 'not in O_1', ffmt(tb(t1)), ffmt(Zc), integ, mem))
        say()
    return details


if __name__ == '__main__':
    main()
