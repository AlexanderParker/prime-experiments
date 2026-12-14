# Session 153, line S: conics inside A_v through the window points (v = 1, 2).
# A conic: Z(m) = Z_0 + mV + binom(m, 2) U (binomial) or Z_0 + mV + m^2 U (monomial), with
# D(Z(m)) = N(1 - Z(m)) + N(1 + Z(m)) = 2 for every m, i.e. E(Z(m)) = 0, E = e_2 + e_4 + ... (Z = X / theta).
# Modes: v1, gate2, conics2 [r3], pr2.  Uses session151a.py and session152a.py (same folder).
import os, sys, math, itertools
from fractions import Fraction
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1
import session152a as s2

x, mm = sp.symbols('x m')
OUT = []
THINV2 = [-1, 0, 1, 0, -1, 0, 1, 0, -1]
WP2 = [1, -1, -1, 0, 0, 1, 1, -1, -1]


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def save(name):
    with open(os.path.join(HERE, 'session153a_%s.txt' % name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


# ---------------------------------------------------------------- exact arithmetic in the c-basis
def mulmats(S):
    n = S['n']; Ms = []
    for k in range(n):
        M = [[0] * n for _ in range(n)]
        for i in range(n):
            col = s1.ccoords(S, (S['basis'][k] * S['basis'][i]).rem(S['m']))
            for r in range(n):
                M[r][i] = col[r]
        Ms.append(M)
    return Ms


def det_int(A):
    # Bareiss, exact for integer matrices
    A = [row[:] for row in A]; n = len(A); sign = 1; prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    A[k], A[i] = A[i], A[k]; sign = -sign; break
            else:
                return 0
        akk = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            Ai = A[i]; Ak = A[k]
            for j in range(k + 1, n):
                Ai[j] = (Ai[j] * akk - aik * Ak[j]) // prev
        prev = akk
    return sign * A[n - 1][n - 1]


def E_exact(Ms, z):
    n = len(Ms)
    M = [[sum(z[k] * Ms[k][r][c] for k in range(n) if z[k]) for c in range(n)] for r in range(n)]
    Im = [[(1 if r == c else 0) - M[r][c] for c in range(n)] for r in range(n)]
    Ip = [[(1 if r == c else 0) + M[r][c] for c in range(n)] for r in range(n)]
    D = det_int(Im) + det_int(Ip)
    assert D % 2 == 0
    return (D - 2) // 2


def zof(z0, V, U, m, form):
    w = m * (m - 1) // 2 if form == 'b' else m * m
    return [a + m * b + w * c for a, b, c in zip(z0, V, U)]


def interp_int(ms, ys):
    # exact coefficients (low to high) of the polynomial through (ms, ys)
    n = len(ms); coef = [Fraction(0)] * n
    for i in range(n):
        num = [Fraction(1)]; den = Fraction(1)
        for j in range(n):
            if j == i:
                continue
            num = [Fraction(0)] + num
            for k in range(len(num) - 1):
                num[k] -= ms[j] * num[k + 1]
            den *= (ms[i] - ms[j])
        for k in range(n):
            coef[k] += ys[i] * num[k] / den
    out = []
    for c in coef:
        assert c.denominator == 1
        out.append(int(c))
    return out


def E_poly(Ms, z0, V, U, form, deg):
    ms = list(range(-(deg // 2), deg - deg // 2 + 1))
    ys = [E_exact(Ms, zof(z0, V, U, m, form)) for m in ms]
    return interp_int(ms, ys)


def members_poly(S, Zm_expr):
    # c(m) = N(1 - Z(m)) - 1
    a = sp.expand(sp.resultant(S['m'].as_expr(), 1 - Zm_expr, x))
    return sp.expand(a - 1)


def zexpr(S, z0, V, U, form):
    Z0 = s1.poly_of(S, z0).as_expr(); Vp = s1.poly_of(S, V).as_expr(); Up = s1.poly_of(S, U).as_expr()
    w = mm * (mm - 1) / 2 if form == 'b' else mm ** 2
    return Z0 + mm * Vp + w * Up


def twins_c(c, ms, window, band):
    rows = []
    for k in ms:
        cv = int(c.subs(mm, k))
        if cv % 6 or cv == 0:
            continue
        y = abs(cv) // 6
        if sp.isprime(6 * y - 1) and sp.isprime(6 * y + 1):
            where = 'window' if 6 * y + 1 < window else ('band' if 6 * y + 1 < band else 'beyond')
            rows.append('m = %d: y = %d (level %d, %s)' % (k, y, s1.v3(y), where))
    return rows


def cqr_check(S, z0, V, U):
    # monomial conic Z0 + mV + m^2 U: F_(q+) - F_(q-) constant (U invertible)
    mp = S['m'].as_expr()
    Up = s1.poly_of(S, U).as_expr()
    Ui = sp.invert(Up, mp, x)
    p = sp.rem(sp.expand(s1.poly_of(S, V).as_expr() * Ui), mp, x)
    qp = sp.rem(sp.expand((1 + s1.poly_of(S, z0).as_expr()) * Ui), mp, x)
    qm = sp.rem(sp.expand(-(1 - s1.poly_of(S, z0).as_expr()) * Ui), mp, x)
    Fp = sp.Poly(sp.resultant(mp, mm ** 2 + p * mm + qp, x), mm).all_coeffs()
    Fm = sp.Poly(sp.resultant(mp, mm ** 2 + p * mm + qm, x), mm).all_coeffs()
    return Fp[:-1] == Fm[:-1], Fp[-1] - Fm[-1]


def even_e(S, U):
    cp = s1.charpoly(S, s1.poly_of(S, U)).all_coeffs()
    e = [(-1) ** k * cp[k] for k in range(S['n'] + 1)]
    return [e[k] for k in range(2, S['n'], 2)], e


# ---------------------------------------------------------------- Eisenstein helpers (level 1)
UNITS = {'1': (1, 0), 'w': (0, 1), 'w^2': (-1, -1), '-1': (-1, 0), '-w': (0, -1), '-w^2': (1, 1)}


def emul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0] - a[1] * b[1])


def enorm(a):
    return a[0] ** 2 - a[0] * a[1] + a[1] ** 2


def phi(d, eps, beta):
    a = emul(UNITS[eps], emul(beta, beta))
    return [d * enorm(beta), d * a[0], d * a[1]]


def eis_rep(z):
    g = math.gcd(*z); w = [a // g for a in z]
    sg = 1 if w[0] > 0 else -1
    tgt = (sg * w[1], sg * w[2]); N = sg * w[0]
    B = int(2 * math.isqrt(N)) + 2
    for b0 in range(-B, B + 1):
        for b1 in range(-B, B + 1):
            beta = (b0, b1)
            if enorm(beta) != N:
                continue
            sq = emul(beta, beta)
            for name, u in UNITS.items():
                if emul(u, sq) == tgt:
                    return sg * g, name, beta
    return None


def estr(a):
    return '%d%+d w' % a if a[1] else '%d' % a[0]


# ---------------------------------------------------------------- v1
def mode_v1():
    say('# Session 153: level 1, the cone and its conics (session153a.py v1)'); say()
    S = s1.setup(1); Ms = mulmats(S)
    rng = np.random.default_rng(153)
    bad = 0
    for _ in range(20):
        z = [int(a) for a in rng.integers(-9, 10, size=3)]
        ev, e = even_e(S, z)
        bad += (ev[0] != 3 * (z[0] ** 2 - z[1] ** 2 + z[1] * z[2] - z[2] ** 2)) or (E_exact(Ms, z) != ev[0])
    say('CE1 form check: e_2(Z) = 3(z_0^2 - z_1^2 + z_1 z_2 - z_2^2) and E_exact = e_2 at 20 random Z in [-9, 9]^3: failures %d.' % bad)
    sg = 0
    for _ in range(20):
        z = [int(a) for a in rng.integers(-9, 10, size=3)]
        sz = s1.ccoords(S, s1.poly_of(S, [0, z[1], z[2]]).compose(S['basis'][2]).rem(S['m']))
        # sigma: theta -> c_2; on the trace-free part z1 c1 + z2 c2 -> multiplication by omega on z1 + z2 w
        sg += (sz[1:] != list(emul((0, 1), (z[1], z[2])))) or sz[0] != 0
    say('Galois check: sigma(z_1 c_1 + z_2 c_2) = trace-free part of omega (z_1 + z_2 w) at 20 random Z: failures %d.' % sg)
    say()
    ver = s2.window_points(S, 30, 30, 289)
    ver.append(([-35, 25, -15], None, None, None))
    say('## CE1: every window point of A_1 (box [-30, 30]^3, members below 289, and the 45 point (-35, 25, -15)) as d (N(beta), eps beta^2)')
    say('| members | y | Z_0 (c-basis) | d | eps | beta | N(beta) | Z_0 = d phi_eps(beta) |'); say('|---|---|---|---|---|---|---|---|')
    firsts = {}
    for z, A, Bn, y in ver:
        Zp = s1.poly_of(S, z); A = s1.norm(S, 1 - Zp); Bn = s1.norm(S, 1 + Zp); y = s1.twin_info(abs(A), abs(Bn))
        r = eis_rep(z)
        d, eps, beta = r
        ok = phi(d, eps, beta) == z
        say('| %d, %d | %s | %s | %d | %s | %s | %d | %s |' % (abs(A), abs(Bn), y, z, d, eps, estr(beta), enorm(beta), ok))
        if y and y not in firsts:
            firsts[y] = (z, d, eps, beta)
    say()
    for name, z in (('T', [1, 0, -1]), ('S', [1, -1, -1]), ('7-line', [7, -5, 3]), ('289-line', [7, -5, -8])):
        d, eps, beta = eis_rep(z)
        say('- %s: W = %s = %d phi_%s(%s), N(beta) = %d' % (name, z, d, eps, estr(beta), enorm(beta)))
    say()
    say('## CP1: conics d phi_eps(beta_0 + m beta_1) through the first window point of each column (monomial form Z_0 + mV + m^2 U)')
    say('| y | Z_0 | beta_0 | beta_1 | V | U | E(Z(m)) = 0 identically | CQR (char. polys equal but constant) | e_2(U) | c(m) = N(1 - Z(m)) - 1, factored | twins, abs(m) <= 6 |')
    say('|---|---|---|---|---|---|---|---|---|---|---|')
    for y in sorted(firsts):
        z, d, eps, b0 = firsts[y]
        for b1 in ((1, 0), (0, 1), (1, 1), (1, -1)):
            if b0[0] * b1[1] - b0[1] * b1[0] == 0:
                continue
            Zs = [phi(d, eps, (b0[0] + k * b1[0], b0[1] + k * b1[1])) for k in (0, 1, 2)]
            U = [(Zs[2][i] - 2 * Zs[1][i] + Zs[0][i]) // 2 for i in range(3)]
            V = [Zs[1][i] - Zs[0][i] - U[i] for i in range(3)]
            ep = E_poly(Ms, z, V, U, 'm', 4)
            cq = cqr_check(S, z, V, U)
            c = members_poly(S, zexpr(S, z, V, U, 'm'))
            tw = twins_c(c, range(-6, 7), 289, 4913)
            say('| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (y, z, estr(b0), estr(b1), V, U, all(a == 0 for a in ep), cq[0],
                                                                       even_e(S, U)[0][0], sp.factor(c), '; '.join(tw) or 'none'))
    say()
    # pair search gate of CP1
    say('## CP1 gate: every conic of A_1 with values at m = +-1 in Z_0 + [-6, 6]^3 (binomial form), first point per column')
    say('| y | Z_0 | points of A_1 in the box | conics (non-degenerate) | degenerate pairs | conics with alpha_1^2 != 4 alpha_0 alpha_2 (monomial form) |')
    say('|---|---|---|---|---|---|')
    R = 6
    for y in sorted(firsts):
        z = firsts[y][0]
        pts = []
        for off in itertools.product(range(-R, R + 1), repeat=3):
            p = [a + b for a, b in zip(z, off)]
            if p[0] ** 2 - p[1] ** 2 + p[1] * p[2] - p[2] ** 2 == 0:
                pts.append(p)
        nd = 0; dg = 0; badc = 0
        q = lambda p: p[0] ** 2 - p[1] ** 2 + p[1] * p[2] - p[2] ** 2
        for P1 in pts:
            for Pm in pts:
                V = [a - b for a, b in zip(P1, z)]; U = [a + b - 2 * c for a, b, c in zip(P1, Pm, z)]
                if not any(V) and not any(U):
                    continue
                if all(q(zof(z, V, U, k, 'b')) == 0 for k in (2, -2, 3)):
                    if np.linalg.matrix_rank(np.array([V, U])) < 2:
                        dg += 1; continue
                    nd += 1
                    # monomial: V' = V - U/2, U' = U/2 ; alpha parts as Eisenstein numbers (rational)
                    a0 = (Fraction(z[1]), Fraction(z[2])); a1 = (Fraction(V[1]) - Fraction(U[1], 2), Fraction(V[2]) - Fraction(U[2], 2))
                    a2 = (Fraction(U[1], 2), Fraction(U[2], 2))
                    l = emul(a1, a1); r = emul(a0, a2); r = (4 * r[0], 4 * r[1])
                    badc += (l != r)
        say('| %d | %s | %d | %d | %d | %d |' % (y, z, len(pts), nd, dg, badc))
    save('v1')


# ---------------------------------------------------------------- level 2: points of A_2 in a box, pair search
def a2_box(S, Ms, z0, R, chunk=200000):
    E = S['E']; n = S['n']; base = 2 * R + 1; total = base ** n; pw = base ** np.arange(n)
    z0a = np.array(z0, dtype=np.int64); pts = []
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk), dtype=np.int64)
        Z = (idx[:, None] // pw) % base - R + z0a
        ze = Z @ E.T
        A = np.prod(1 - ze, axis=1); B = np.prod(1 + ze, axis=1)
        ok = np.abs(A + B - 2) < 1e-9 * (np.abs(A) + np.abs(B)) + 1e-6
        for z in Z[ok]:
            zl = [int(a) for a in z]
            if E_exact(Ms, zl) == 0:
                pts.append(zl)
    return pts


def pair_search(S, Ms, z0, pts):
    E = S['E']; P = np.array(pts, dtype=np.int64); z0a = np.array(z0, dtype=np.int64)
    Pe = P @ E.T; z0e = z0a @ E.T
    found = []
    for i in range(len(P)):
        ok = np.ones(len(P), bool)
        for a, b, c in ((3, 1, -3), (1, 3, -3), (6, 3, -8), (3, 6, -8)):
            ze = a * Pe[i] + b * Pe + c * z0e
            A = np.prod(1 - ze, axis=1); B = np.prod(1 + ze, axis=1)
            ok &= np.abs(A + B - 2) < 1e-9 * (np.abs(A) + np.abs(B)) + 1e-6
        for j in np.where(ok)[0]:
            V = [int(u) for u in P[i] - z0a]; U = [int(u) for u in P[i] + P[j] - 2 * z0a]
            if not any(V) and not any(U):
                continue
            ep = E_poly(Ms, z0, V, U, 'b', 16)
            if all(a == 0 for a in ep):
                found.append((V, U))
    return found


def prim(w):
    g = math.gcd(*w); w = [a // g for a in w]
    s = next(a for a in w if a)
    return tuple(a if s > 0 else -a for a in w)


def report_conics(S, z0, found, label):
    nd = [(V, U) for V, U in found if np.linalg.matrix_rank(np.array([V, U])) == 2]
    dg = [(V, U) for V, U in found if np.linalg.matrix_rank(np.array([V, U])) < 2]
    return nd, dg


def conic_rows(S, z0, nd, y):
    rows = []
    for V, U in nd:
        ev, e = even_e(S, U)
        Vm = [Fraction(a) - Fraction(b, 2) for a, b in zip(V, U)]
        c = members_poly(S, zexpr(S, z0, V, U, 'b'))
        tw = twins_c(c, range(-6, 7), 2809, 148877)
        rows.append('| %s | %s | %s | %s | e_8(U) = %s; (e_2, e_4, e_6)(U) = %s | %s | %s |' % (
            y, z0, V, U, e[8], ev[:3], sp.factor(c), '; '.join(tw) or 'none'))
    return rows


def mode_gate2():
    say('# Session 153: gate of the pair search at level 2 on tower points (session153a.py gate2)'); say()
    S = s1.setup(2); Ms = mulmats(S)
    bad = 0
    rng = np.random.default_rng(1532)
    for _ in range(6):
        z = [int(a) for a in rng.integers(-3, 4, size=9)]
        ev, e = even_e(S, z)
        bad += (E_exact(Ms, z) != sum(ev))
    say('E_exact = e_2 + e_4 + e_6 + e_8 (exact characteristic polynomial) at 6 random Z in [-3, 3]^9: failures %d.' % bad)
    say('Tower lines identically in A_2 (E_poly of Z_0 + mW, W = W\', 1/theta): %s, %s.' % (
        all(a == 0 for a in E_poly(Ms, [0] * 9, WP2, [0] * 9, 'm', 16)), all(a == 0 for a in E_poly(Ms, [0] * 9, THINV2, [0] * 9, 'm', 16))))
    say()
    say('Box: P_1, P_-1 in Z_0 + [-2, 2]^9 (binomial form Z_0 + mV + binom(m, 2) U, V = P_1 - Z_0, U = P_1 + P_-1 - 2 Z_0).')
    say('| Z_0 | points of A_2 in the box | conics found (exact) | degenerate (V, U dependent) | non-degenerate |'); say('|---|---|---|---|---|')
    allrows = []
    for z0 in ([2 * a for a in WP2], [-a for a in WP2], [3 * a for a in THINV2]):
        pts = a2_box(S, Ms, z0, 2)
        found = pair_search(S, Ms, z0, pts)
        nd, dg = report_conics(S, z0, found, '')
        say('| %s | %d | %d | %d | %d |' % (z0, len(pts), len(found), len(dg), len(nd)))
        dirs = sorted(set(prim(V if any(V) else U) for V, U in dg))
        allrows.append('- %s: degenerate directions (primitive, up to sign): %s' % (z0, [list(d) for d in dirs]))
        allrows += conic_rows(S, z0, nd, '-')
    say()
    for r in allrows:
        say(r)
    # the trace-free sign flip at level 2
    say()
    for name, W in (('1/theta', THINV2), ("W'", WP2)):
        iw = [W[0]] + [-a for a in W[1:]]
        ev, e = even_e(S, iw)
        say('- trace-free sign flip of %s: %s, even e_k = %s, E = %d' % (name, iw, ev, E_exact(Ms, iw)))
    save('gate2')


def mode_cr1():
    say('# Session 153: CR1, the members on every ruling of A_1 in closed form (session153a.py cr1)'); say()
    say('Claim: on Z = d phi_eps(beta), beta^3 = a + b w: c = N(1 - Z) - 1 = A d^3 - 3 N(beta) d with A = (a + b)^2 if eps in')
    say('{-1, -w, -w^2} (T-type) and A = 3(a - b)^2 if eps in {1, w, w^2} (S-type); (a + b)^2 + 3(a - b)^2 = 4 N(beta)^3.')
    S = s1.setup(1)
    bad = 0; tot = 0; rows = []
    for b0 in range(-4, 5):
        for b1 in range(-4, 5):
            beta = (b0, b1)
            if beta == (0, 0):
                continue
            c3 = emul(beta, emul(beta, beta)); a, b = c3
            for eps in UNITS:
                Tt = eps.startswith('-')
                A = (a + b) ** 2 if Tt else 3 * (a - b) ** 2
                for d in (-2, 1, 3):
                    z = phi(d, eps, beta)
                    c = s1.norm(S, 1 - s1.poly_of(S, z)) - 1
                    tot += 1
                    bad += (c != A * d ** 3 - 3 * enorm(beta) * d) or ((a + b) ** 2 + 3 * (a - b) ** 2 != 4 * enorm(beta) ** 3)
    say('Checked: beta = b_0 + b_1 w, b_i in [-4, 4], every eps, d in {-2, 1, 3}: %d cases, failures %d.' % (tot, bad))
    say()
    say('| ruling | beta | beta^3 = a + b w | eps class | A | c(d) |'); say('|---|---|---|---|---|---|')
    for name, z in (('T', [1, 0, -1]), ('S', [1, -1, -1]), ('7-line', [7, -5, 3]), ('289-line', [7, -5, -8])):
        d, eps, beta = eis_rep(z)
        a, b = emul(beta, emul(beta, beta)); Tt = eps.startswith('-')
        A = (a + b) ** 2 if Tt else 3 * (a - b) ** 2
        say('| %s %s | %s | %d %+d w | %s | %d | %d d^3 - %d d |' % (name, z, estr(beta), a, b, 'T-type' if Tt else 'S-type', A, A, 3 * enorm(beta)))
    save('cr1')


def mode_gate1p():
    say('# Session 153: positive gate of the level-2 pair-search code, run at level 1 (session153a.py gate1p)'); say()
    S = s1.setup(1); Ms = mulmats(S)
    say('Same functions a2_box and pair_search as conics2 (exact check at m = -8..8), box Z_0 + [-6, 6]^3; to compare with the CP1 gate of _v1.txt.')
    say('| Z_0 | points in the box | conics (exact) | degenerate | non-degenerate |'); say('|---|---|---|---|---|')
    for z0 in ([3, -3, -3], [4, -4, -4], [-6, -6, -6]):
        pts = a2_box(S, Ms, z0, 6)
        found = pair_search(S, Ms, z0, pts)
        nd, dg = report_conics(S, z0, found, '')
        say('| %s | %d | %d | %d | %d |' % (z0, len(pts), len(found), len(dg), len(nd)))
    save('gate1p')


def load_cols():
    cols = {}
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            y = s1.twin_info(abs(a[0]), abs(a[1]))
            if y:
                cols.setdefault(y, []).append(a[2:])
    for y in cols:
        cols[y] = sorted(cols[y], key=lambda z: (max(abs(a) for a in z), sum(abs(a) for a in z)))
    return cols


def mode_conics2():
    r3 = len(sys.argv) > 2 and sys.argv[2] == 'r3'
    say('# Session 153: conics inside A_2 through level-2 window points (session153a.py conics2%s)' % (' r3' if r3 else '')); say()
    S = s1.setup(2); Ms = mulmats(S); cols = load_cols()
    per = 1 if r3 else 12; R = 3 if r3 else 2
    say('Columns: %s. Points per column: up to %d (smallest max |z_i|). Box: P_1, P_-1 in Z_0 + [-%d, %d]^9 (%d points).' % (sorted(cols), per, R, R, (2 * R + 1) ** 9))
    say('Binomial form Z_0 + mV + binom(m, 2) U with V = P_1 - Z_0, U = P_1 + P_-1 - 2 Z_0; float filter at m = +-2, +-3; exact E(Z(m)) = 0 at m = -8..8.')
    say()
    say('| y | level | Z_0 | points of A_2 in the box | conics (exact) | degenerate | non-degenerate |'); say('|---|---|---|---|---|---|---|')
    rows = []
    for y in sorted(cols):
        for z0 in cols[y][:per]:
            pts = a2_box(S, Ms, z0, R)
            found = pair_search(S, Ms, z0, pts)
            nd, dg = report_conics(S, z0, found, '')
            say('| %d | %d | %s | %d | %d | %d | %d |' % (y, s1.v3(y), z0, len(pts), len(found), len(dg), len(nd)))
            rows += conic_rows(S, z0, nd, y)
    say()
    if rows:
        say('## Non-degenerate conics')
        say('| y | Z_0 | V | U | axis | c(m) factored | twins, abs(m) <= 6 |'); say('|---|---|---|---|---|---|---|')
        for r in rows:
            say(r)
    else:
        say('No non-degenerate conic inside A_2 through any searched point in the box.')
    save('conics2' + ('_r3' if r3 else ''))


# ---------------------------------------------------------------- CPR certificate mod p
def cpr_cert(S, Ms, z0, U, p, deg):
    n = S['n']
    # h = grad E at z0 (coefficient of t in E(z0 + t e_i)), and h.U
    def lin(Wd):
        c = E_poly(Ms, z0, Wd, [0] * n, 'm', n - 1)
        return c[1]
    h = [lin([1 if j == i else 0 for j in range(n)]) for i in range(n)]
    hU = sum(a * b for a, b in zip(h, U))
    assert hU == lin(U)
    if hU % p == 0:
        return h, hU, None, None
    surv = []; tested = 0
    for Vt in itertools.product(range(p), repeat=n):
        if sum(a * b for a, b in zip(h, Vt)) % p:
            continue
        for k in range(p):
            if not any(Vt) and k == 0:
                continue
            Uk = [k * a for a in U]
            tested += 1
            # quick necessary test: values at m = 1..p vanish mod p
            if any(E_exact(Ms, zof(z0, list(Vt), Uk, mv, 'm')) % p for mv in range(1, p + 1)):
                continue
            c = E_poly(Ms, z0, list(Vt), Uk, 'm', deg)
            if all(a % p == 0 for a in c):
                surv.append((list(Vt), k))
    return h, hU, tested, surv


def gcoef(Ms, z0, V, U, deg):
    # E(Z_0 + mV + sU) = sum g[a][b] m^a s^b, a + b <= deg (exact)
    ms = list(range(deg + 1)); A = []
    for s in range(deg + 1):
        vals = [E_exact(Ms, [a + m * b + s * c for a, b, c in zip(z0, V, U)]) for m in ms]
        A.append(interp_int(ms, vals))
    g = [interp_int(list(range(deg + 1)), [A[s][a] for s in range(deg + 1)]) for a in range(deg + 1)]
    return g


def reduced(g, k, deg):
    # R_j(V, k) = c_j / k^max(0, j - deg), c_j = sum_{a + 2b = j} g[a][b] k^b, j = 1..2 deg
    R = []
    for j in range(1, 2 * deg + 1):
        sh = max(0, j - deg); tot = 0
        for b in range(0, deg + 1):
            a = j - 2 * b
            if 0 <= a <= deg and a + b <= deg:
                assert b >= sh
                tot += g[a][b] * k ** (b - sh)
        R.append(tot)
    return R


def cpr2_reduced(S, Ms, z0, U):
    n = S['n']; deg = n - 1
    g0 = gcoef(Ms, z0, [0] * n, U, deg)
    h = []
    for i in range(n):
        Vi = [1 if j == i else 0 for j in range(n)]
        h.append(E_poly(Ms, z0, Vi, [0] * n, 'm', deg)[1])
    hU = sum(a * b for a, b in zip(h, U))
    if hU % 2 == 0:
        return hU, None, None
    surv = []; tested = 0
    for Vt in itertools.product(range(2), repeat=n):
        if sum(a * b for a, b in zip(h, Vt)) % 2:
            continue
        g = gcoef(Ms, z0, list(Vt), U, deg)
        for k in (0, 1):
            if not any(Vt) and k == 0:
                continue
            tested += 1
            if all(r % 2 == 0 for r in reduced(g, k, deg)):
                surv.append((list(Vt), k))
    return hU, tested, surv


def mode_pr2b():
    say('# Session 153: CPR at p = 2 with the reduced system (session153a.py pr2b)'); say()
    say('For k != 0 the coefficient c_j of m^j (j > n - 1) is divisible by k^(j - n + 1) as a polynomial; R_j = c_j / k^(j - n + 1).')
    say('A certificate at (Z_0, U): h.U odd and no (V, k) != (0, 0) mod 2 with all R_j = 0 mod 2 (session153.md 1.6, with R_j for c_j).')
    say()
    S1 = s1.setup(1); M1 = mulmats(S1)
    say('## Gate at level 1 (CPR holds: survivors expected when h.U is odd)')
    say('| Z_0 | U | h.U | candidates | survivors (V, k) mod 2 |'); say('|---|---|---|---|---|')
    for z0 in ([-28, 20, -12], [-35, 25, -15], [4, -4, -4], [-6, -6, -6], [21, -9, -24]):
        for U in ([1, 0, -1], [1, -1, -1], [1, 1, 1], [1, 1, 0]):
            hU, tested, surv = cpr2_reduced(S1, M1, z0, U)
            say('| %s | %s | %d | %s | %s |' % (z0, U, hU, tested if tested is not None else 'h.U even', surv if surv is not None else '-'))
    say()
    S = s1.setup(2); Ms = mulmats(S); cols = load_cols()
    if len(sys.argv) > 3:
        yy, upto = int(sys.argv[2]), int(sys.argv[3])
        say('## Level 2, column %d: window points 7..%d in order (after the six of _pr2b.txt), until a certificate' % (yy, upto))
        say('| y | Z_0 | U | h.U | candidates | survivors (V, k) mod 2 | verdict |'); say('|---|---|---|---|---|---|---|')
        for z0 in cols[yy][6:upto]:
            for name, U in (('1/theta_2', THINV2), ("W'", WP2)):
                hU, tested, surv = cpr2_reduced(S, Ms, z0, U)
                if surv is None:
                    say('| %d | %s | %s | %d | - | h.U even | - |' % (yy, z0, name, hU)); continue
                say('| %d | %s | %s | %d | %d | %s | %s |' % (yy, z0, name, hU, tested, surv or 'none', 'certificate: no parabola over Q' if not surv else 'survivors'))
                if not surv:
                    save('pr2b_%d' % yy); return
        save('pr2b_%d' % yy); return
    say('## Level 2: window points in order (smallest max |z_i|), up to 6 per column, until a certificate')
    say('| y | Z_0 | U | h.U | candidates | survivors (V, k) mod 2 | verdict |'); say('|---|---|---|---|---|---|---|')
    for y in sorted(cols):
        done = False
        for z0 in cols[y][:6]:
            for name, U in (('1/theta_2', THINV2), ("W'", WP2)):
                hU, tested, surv = cpr2_reduced(S, Ms, z0, U)
                if surv is None:
                    say('| %d | %s | %s | %d | - | h.U even | - |' % (y, z0, name, hU)); continue
                ok = not surv
                say('| %d | %s | %s | %d | %d | %s | %s |' % (y, z0, name, hU, tested, surv or 'none', 'certificate: no parabola over Q' if ok else 'survivors'))
                if ok:
                    done = True; break
            if done:
                break
    save('pr2b')


def mode_pr2():
    say('# Session 153: CPR, the parabola rule along a tower direction, certificates mod p (session153a.py pr2)'); say()
    say('A certificate at (Z_0, U, p): p does not divide h.U (h = grad E at Z_0) and no (V, k) != (0, 0) mod p, with h.V = 0 mod p,')
    say('makes E(Z_0 + mV + m^2 kU) = 0 mod p as a polynomial in m. Then no rational V, k != 0 give a parabola (session153.md 1.6).')
    say()
    # gate at level 1: CPR holds, so survivors must exist whenever p does not divide h.U
    S1 = s1.setup(1); M1 = mulmats(S1)
    say('## Gate at level 1 (CPR holds there: survivors expected whenever p does not divide h.U)')
    say('| Z_0 | U | p | h | h.U | candidates tested | survivors (V, k) mod p |'); say('|---|---|---|---|---|---|---|')
    for z0 in ([-28, 20, -12], [-35, 25, -15], [4, -4, -4]):
        for U in ([1, 0, -1], [1, -1, -1]):
            for p in (2, 3, 5):
                h, hU, tested, surv = cpr_cert(S1, M1, z0, U, p, 4)
                say('| %s | %s | %d | %s | %d | %s | %s |' % (z0, U, p, h, hU, tested if tested is not None else 'p | h.U', surv if surv is not None else '-'))
    say()
    S = s1.setup(2); Ms = mulmats(S); cols = load_cols()
    say('## Level 2: first window point of each column (smallest max |z_i|), U = 1/theta_2 and W\'')
    say('| y | Z_0 | U | p | h.U | candidates tested | survivors (V, k) mod p | verdict |'); say('|---|---|---|---|---|---|---|---|')
    for y in sorted(cols):
        z0 = cols[y][0]
        for name, U in (('1/theta_2', THINV2), ("W'", WP2)):
            verdict = 'no certificate'
            for p in (2, 3):
                h, hU, tested, surv = cpr_cert(S, Ms, z0, U, p, 16)
                if surv is None:
                    say('| %d | %s | %s | %d | %d | - | p divides h.U | - |' % (y, z0, name, p, hU)); continue
                ok = not surv
                say('| %d | %s | %s | %d | %d | %d | %s | %s |' % (y, z0, name, p, hU, tested, surv if surv else 'none',
                                                              'certificate: no parabola' if ok else 'survivors'))
                if ok:
                    break
    save('pr2')


if __name__ == '__main__':
    {'v1': mode_v1, 'cr1': mode_cr1, 'gate2': mode_gate2, 'gate1p': mode_gate1p, 'conics2': mode_conics2, 'pr2': mode_pr2, 'pr2b': mode_pr2b}[sys.argv[1]]()
