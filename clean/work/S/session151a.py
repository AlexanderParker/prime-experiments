# Session 151, line S: the aligned set A_v at levels 1 and 2 in K_v = Q(theta_v), theta_v = 2cos(2 pi / 3^(v+1)).
# Element Z in the basis 1, c_1, ..., c_(n-1), c_k = zeta^k + zeta^-k; X = theta Z.
# N(X - theta) = N(1 - Z), N(X + theta) = -N(1 + Z); D(X) = N(1 - Z) + N(1 + Z) = 2 + 2 sum_j e_(2j)(Z).
# Modes: form, lin, v1, box2, twist2, lines.  Output: session151a_<mode>.txt beside this script.
import os, sys, math, itertools
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
x, t = sp.symbols('x t')
OUT = []


def say(s=''):
    OUT.append(str(s))
    print(s, flush=True)


def save(mode):
    with open(os.path.join(HERE, 'session151a_%s.txt' % mode), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


def setup(v):
    Q = 3 ** (v + 1); n = 3 ** v
    p = x
    for _ in range(v):
        p = sp.expand(p ** 3 - 3 * p)
    m = sp.Poly(p + 1, x)
    js = [j for j in range(1, Q // 2 + 1) if j % 3 != 0]
    assert len(js) == n
    th = np.array([2 * math.cos(2 * math.pi * j / Q) for j in js])
    cpol = [sp.Poly(2, x), sp.Poly(x, x)]
    for k in range(2, Q):
        cpol.append((sp.Poly(x, x) * cpol[-1] - cpol[-2]).rem(m))
    basis = [sp.Poly(1, x)] + cpol[1:n]
    E = np.array([[1.0] + [2 * math.cos(2 * math.pi * j * k / Q) for k in range(1, n)] for j in js])
    # power basis -> c basis conversion: column k of B is the power coordinates of basis[k]
    B = sp.Matrix(n, n, lambda i, k: basis[k].as_expr().coeff(x, i) if i > 0 else basis[k].as_expr().subs(x, 0))
    S = dict(v=v, Q=Q, n=n, m=m, js=js, th=th, cpol=cpol, basis=basis, E=E, B=B, Binv=B.inv())
    S['units'] = make_units(S)
    return S


def poly_of(S, z):
    f = sp.Poly(0, x)
    for k, zk in enumerate(z):
        if zk:
            f = f + int(zk) * S['basis'][k]
    return f


def pcoords(S, f):
    f = f.rem(S['m'])
    return [int(f.as_expr().coeff(x, i)) if i > 0 else int(f.as_expr().subs(x, 0)) for i in range(S['n'])]


def ccoords(S, f):
    v = S['Binv'] * sp.Matrix(pcoords(S, f))
    return [int(a) for a in v]


def norm(S, f):
    return int(sp.resultant(S['m'].as_expr(), f.as_expr(), x))


def charpoly(S, f):
    return sp.Poly(sp.resultant(S['m'].as_expr(), t - f.as_expr(), x), t)


def emb(S, f):
    return np.array([float(f.as_expr().subs(x, sp.Float(th, 30))) for th in S['th']])


def make_units(S):
    Q = S['Q']; res = []
    for a in range(2, (Q - 1) // 2 + 1):
        if a % 3 == 0:
            continue
        at = a if a % 2 == 1 else Q - a
        f = sp.Poly(1, x)
        for i in range(1, (at - 1) // 2 + 1):
            f = f + S['cpol'][i]
        res.append((a, f.rem(S['m'])))
    return res


def esym(Zemb):
    # rows: embeddings of an element; returns e_0..e_n (char poly prod (t - z) = sum (-1)^k e_k t^(n-k))
    N, n = Zemb.shape
    c = np.zeros((N, n + 1)); c[:, 0] = 1.0
    for j in range(n):
        c[:, 1:] = c[:, 1:] - Zemb[:, j:j + 1] * c[:, :-1]
    sg = np.array([(-1) ** k for k in range(n + 1)])
    return c * sg


def fac(N):
    N = abs(int(N))
    if N < 2:
        return str(N)
    return ' * '.join('%d^%d' % (p, e) if e > 1 else str(p) for p, e in sorted(sp.factorint(N).items()))


def v3(y):
    k = 0
    while y % 3 == 0 and y:
        y //= 3; k += 1
    return k


def alldeep(N, mod):
    return all(p % mod in (1, mod - 1) for p in sp.factorint(abs(N)))


def twin_info(P, Pp):
    lo = min(P, Pp)
    if abs(P - Pp) != 2 or (lo + 1) % 6:
        return None
    y = (lo + 1) // 6
    return y


# ---------------------------------------------------------------- form
def mode_form():
    say('# Session 151: FORM (session151a.py form)'); say()
    for v in (1, 2):
        S = setup(v); n = S['n']
        say('## level %d: degree %d, minimal polynomial of theta: %s' % (v, n, S['m'].as_expr()))
        say('- unit generators u_a = 1 + c_1 + ... + c_((a~-1)/2) (a~ the odd one of a, 3^(v+1) - a), with norms: '
            + ', '.join('u_%d: %d' % (a, norm(S, f)) for a, f in S['units']))
        th = sp.Poly(x, x)
        say('- N(theta) = %d, N(2 - theta) = %d' % (norm(S, th), norm(S, 2 - th)))
        rng = np.random.default_rng(151 + v)
        bad = 0; rows = []
        for trial in range(12):
            z = [int(a) for a in rng.integers(-3, 4, size=n)]
            Z = poly_of(S, z)
            Xp = (th * Z).rem(S['m'])
            a1 = norm(S, Xp - th); a2 = norm(S, Xp + th)
            b1 = norm(S, 1 - Z); b2 = norm(S, 1 + Z)
            cp = charpoly(S, Z).all_coeffs()  # t^n, ..., const ; coeff of t^(n-k) = (-1)^k e_k
            e = [(-1) ** k * int(cp[k]) for k in range(n + 1)]
            Dform = 2 * sum(e[k] for k in range(0, n + 1, 2))
            ok = (a1 == b1) and (a2 == -b2) and (a1 - a2 == Dform)
            bad += (not ok)
            if trial < 4:
                rows.append('| %s | %d | %d | %d | %s |' % (z, a1, a2, a1 - a2, ok))
        say('- check at 12 random Z in [-3, 3]^%d: N(X - theta) = N(1 - Z), N(X + theta) = -N(1 + Z), D = 2 sum e_(2j)(Z): failures %d'
            % (n, bad))
        say('| Z (c-basis) | N(X - theta) | N(X + theta) | D | identity holds |'); say('|---|---|---|---|---|')
        for r in rows:
            say(r)
        # integer line: Z = m / theta
        thinv = sp.Poly(sp.invert(x, S['m'].as_expr(), x), x)
        say('- 1/theta in the c-basis: %s; its characteristic polynomial: %s' % (ccoords(S, thinv), charpoly(S, thinv).as_expr()))
        # quadratic part 2 e_2(Z) = Tr(Z)^2 - Tr(Z^2): Gram matrix in the c-basis
        E = S['E']
        tr = E.sum(axis=0)
        G = np.outer(tr, tr) - (E.T @ E)
        Gi = np.rint(G).astype(int)
        assert np.max(np.abs(G - Gi)) < 1e-6
        say('- quadratic part of D in the c-basis of Z: D_2(Z) = 2 e_2(Z) = Tr(Z)^2 - Tr(Z^2) = z^T G z, G =')
        for r in Gi:
            say('    ' + ' '.join('%4d' % a for a in r))
        Gs = sp.Matrix(Gi.tolist())
        ev = np.linalg.eigvalsh(G)
        say('  det G = %s; eigenvalue signs (+, -, 0) = (%d, %d, %d)' % (Gs.det(), int((ev > 1e-9).sum()), int((ev < -1e-9).sum()),
                                                                     int((abs(ev) <= 1e-9).sum())))
        # in the power basis of X: Z = X / theta, z = Binv * pcoords(X / theta)
        Minv = sp.zeros(n, n)
        for i in range(n):
            col = pcoords(S, (sp.Poly(x ** i, x) * thinv).rem(S['m']))
            Minv[:, i] = S['Binv'] * sp.Matrix(col)
        GX = Minv.T * Gs * Minv
        say('- the same quadratic part in the power coordinates of X (x_0 + x_1 theta + ...): G_X =')
        for i in range(n):
            say('    ' + ' '.join('%5s' % GX[i, k] for k in range(n)))
        if v == 1:
            a, b, c = sp.symbols('a b c')
            q = sp.expand((sp.Matrix([a, b, c]).T * GX * sp.Matrix([a, b, c]))[0])
            say('  at level 1: X^T G_X X = %s; S150 had D = 2 - 2Q, Q = -6ab + 3ac - 3b^2 + 3c^2, so D_2 = -2Q: %s'
                % (q, sp.expand(q + 2 * (-6 * a * b + 3 * a * c - 3 * b ** 2 + 3 * c ** 2)) == 0))
        if v == 2:
            Xg = sp.Poly(-1 + x - 2 * x ** 3 + x ** 4 + x ** 5, x)
            Zg = (Xg * thinv).rem(S['m'])
            say('- the manager\'s point X = (-1, 1, 0, -2, 1, 1, 0, 0, 0) (power basis): N(X - theta) = %d, N(X + theta) = %d; Z = X/theta in the c-basis = %s'
                % (norm(S, Xg - th), norm(S, Xg + th), ccoords(S, Zg)))
        say()
    save('form')


# ---------------------------------------------------------------- lin
def mode_lin():
    say('# Session 151: LIN, lines on A_2 (session151a.py lin)'); say()
    S = setup(2); n = 9; E = S['E']; r = 2; base = 2 * r + 1
    say('Box: W = w_0 + w_1 c_1 + ... + w_8 c_8, each w_i in [-%d, %d] (%d points). Kept: e_2 = e_4 = e_6 = e_8 = 0 (|e| < 0.5 in floats, then exact).'
        % (r, r, base ** n))
    pw = base ** np.arange(n); total = base ** n; cands = []
    for s in range(0, total, 200000):
        idx = np.arange(s, min(total, s + 200000), dtype=np.int64)
        W = ((idx[:, None] // pw) % base - r)
        e = esym(W @ E.T)
        ok = (np.abs(e[:, 2]) < 0.5) & (np.abs(e[:, 4]) < 0.5) & (np.abs(e[:, 6]) < 0.5) & (np.abs(e[:, 8]) < 0.5)
        for w in W[ok]:
            if any(w):
                cands.append([int(a) for a in w])
    thinv = sp.Poly(sp.invert(x, S['m'].as_expr(), x), x)
    triv = charpoly(S, thinv).as_expr()
    trivn = sp.expand(-triv.subs(t, -t))
    say('Trivial directions: +-1/theta and its conjugates, characteristic polynomial %s or %s.' % (triv, trivn)); say()
    say('| W (c-basis) | characteristic polynomial (exact) | trivial |'); say('|---|---|---|')
    nt = 0
    for w in cands:
        cp = charpoly(S, poly_of(S, w)).as_expr()
        tv = sp.expand(cp - triv) == 0 or sp.expand(cp - trivn) == 0
        cpc = sp.Poly(cp, t).all_coeffs()
        evenzero = all(cpc[k] == 0 for k in (2, 4, 6, 8))
        if not evenzero:
            continue
        nt += (not tv)
        say('| %s | %s | %s |' % (w, cp, tv))
    say(); say('Directions found: %d; nontrivial: %d.' % (len([1 for w in cands]), nt))
    save('lin')


# ---------------------------------------------------------------- box search (shared)
def box_search(S, r, bound, members, chunk=200000, r0=None):
    n = S['n']; E = S['E']; r0 = r if r0 is None else r0
    rs = np.array([r0] + [r] * (n - 1)); bs = 2 * rs + 1; total = int(np.prod(bs)); pw = np.concatenate([[1], np.cumprod(bs)[:-1]])
    pts = []; gens = {}
    mem = np.array(sorted(members), dtype=float)
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk), dtype=np.int64)
        Z = ((idx[:, None] // pw) % bs - rs)
        ze = Z @ E.T
        A = np.prod(1 - ze, axis=1); Bn = np.prod(1 + ze, axis=1)
        ok = (np.abs(A) < bound) & (np.abs(Bn) < bound) & (np.abs(A) > 1.5) & (np.abs(Bn) > 1.5) & \
             ((np.abs(A + Bn - 2) < 0.01) | (np.abs(A + Bn + 2) < 0.01))
        for z, a, b in zip(Z[ok], A[ok], Bn[ok]):
            pts.append(([int(u) for u in z], int(round(a)), int(round(b))))
        if len(mem):
            ra = np.rint(np.abs(A))
            hit = np.isin(ra, mem) & (np.abs(np.abs(A) - ra) < 0.01)
            for z, a in zip(Z[hit], ra[hit]):
                a = int(a)
                if len(gens.get(a, [])) < 2:
                    gens.setdefault(a, []).append([int(u) for u in z])
    return pts, gens


def verify_points(S, pts):
    out = []
    for z, a, b in pts:
        Z = poly_of(S, z)
        A = norm(S, 1 - Z); Bn = norm(S, 1 + Z)
        if A + Bn not in (2, -2):
            continue
        y = twin_info(abs(A), abs(Bn))
        out.append((z, A, Bn, y))
    return out


def report_points(S, ver, window, band, levelset):
    n = S['n']; Nv = 2 * 3 ** (S['v'] + 1)
    byy = {}
    for z, A, Bn, y in ver:
        key = (min(abs(A), abs(Bn)), max(abs(A), abs(Bn)))
        byy.setdefault(key, []).append((z, A, Bn, y))
    th = sp.Poly(x, x)
    say('| members | y | level of y | both prime | all-deep at v (every prime +-1 mod %d) | below F_v^2 | points (+-Z counted once each sign) | first point Z (c-basis) | X = theta Z (power basis) | e_2, e_4, ... of Z |' % Nv)
    say('|---|---|---|---|---|---|---|---|---|---|')
    for key in sorted(byy):
        L = byy[key]; z, A, Bn, y = L[0]
        Z = poly_of(S, z); Xp = (th * Z).rem(S['m'])
        cp = charpoly(S, Z).all_coeffs(); e = [(-1) ** k * int(cp[k]) for k in range(n + 1)]
        ev = [e[k] for k in range(2, n + 1, 2)]
        pr = sp.isprime(key[0]) and sp.isprime(key[1])
        dp = alldeep(key[0], Nv) and alldeep(key[1], Nv)
        say('| %d = %s, %d = %s | %s | %s | %s | %s | %s | %d | %s | %s | %s |' % (
            key[0], fac(key[0]), key[1], fac(key[1]), y if y else '-', v3(y) if y else '-', pr, dp,
            key[1] < window, len(L), z, pcoords(S, Xp), ev))
    return byy


# ---------------------------------------------------------------- v1
def mode_v1():
    say('# Session 151: level 1 in the coordinate Z = X/theta (session151a.py v1)'); say()
    S = setup(1); r = 30
    say('## Box: Z = z_0 + z_1 c_1 + z_2 c_2, z_i in [-%d, %d]; kept: N(1 - Z) + N(1 + Z) = +-2, both |N| in (1, 4913).' % (r, r))
    members = [107, 109, 269, 271]
    pts, gens = box_search(S, r, 4913, members)
    ver = verify_points(S, pts)
    report_points(S, ver, 289, 4913, None)
    say()
    say('## Unit twists at level 1 for the level-2 columns 18 (107, 109) and 45 (269, 271)')
    twist(S, gens, [(107, 109), (269, 271)], R=60)
    save('v1')


def twist(S, gens, pairs, R, chunk=200000):
    n = S['n']; U = S['units']; r = len(U)
    Uemb = np.array([emb(S, f) for a, f in U])  # r x n
    L = np.log(np.abs(Uemb)); Sg = (Uemb < 0).astype(np.int64)
    base = 2 * R + 1; total = base ** r; pw = base ** np.arange(r)
    say('Units: %s (rank %d, the cyclotomic units; class number 1 and h^+ = 1 make them the full unit group up to -1).'
        % (', '.join('u_%d' % a for a, f in U), r))
    say('Exponent box: every exponent in [-%d, %d] (%d units), both signs of alpha.' % (R, R, total))
    say()
    say('| pair | generator alpha (c-basis Z = 1 - alpha) with |N(alpha)| = p | solutions alpha u with N(alpha u) + N(2 - alpha u) = +-2 | first solutions: unit exponents, sign, Z = 1 - alpha u (c-basis) |')
    say('|---|---|---|---|')
    for p, pp in pairs:
        if p not in gens:
            say('| (%d, %d) | no generator of norm %d in the box | - | - |' % (p, pp, p)); continue
        z0 = gens[p][0]
        alpha = (1 - poly_of(S, z0)).rem(S['m'])
        ae = emb(S, alpha)
        sols = []
        for s in range(0, total, chunk):
            idx = np.arange(s, min(total, s + chunk), dtype=np.int64)
            ex = (idx[:, None] // pw) % base - R
            ue = np.exp(ex @ L) * np.where(((ex % 2) @ Sg) % 2 == 1, -1.0, 1.0)
            for sg in (1, -1):
                au = sg * ae[None, :] * ue
                A = np.prod(au, axis=1); Bn = np.prod(2 - au, axis=1)
                ok = np.abs(np.abs(A + Bn) - 2) < 0.1
                for e in ex[ok]:
                    sols.append(([int(u) for u in e], sg))
        exact = []
        for e, sg in sols:
            f = sp.Poly(sg, x) * alpha
            for (a, uf), k in zip(U, e):
                if k > 0:
                    f = (f * uf ** k).rem(S['m'])
                elif k < 0:
                    ui = sp.Poly(sp.invert(uf.as_expr(), S['m'].as_expr(), x), x)
                    f = (f * ui ** (-k)).rem(S['m'])
            A = norm(S, f); Bn = norm(S, 2 - f)
            if A + Bn in (2, -2) and {abs(A), abs(Bn)} == {p, pp}:
                exact.append((e, sg, ccoords(S, (1 - f).rem(S['m']))))
        say('| (%d, %d) | Z = %s | %d (float candidates %d) | %s |' % (p, pp, z0, len(exact), len(sols),
                                                                     '; '.join('%s, %+d, Z = %s' % (e, sg, zz) for e, sg, zz in exact[:4]) or 'none'))
    say()


# ---------------------------------------------------------------- box2
def mode_box2():
    say('# Session 151: EW (=>) at level 2, the box search (session151a.py box2)'); say()
    S = setup(2); r = 3; r0 = 6
    say('Box: Z = z_0 + z_1 c_1 + ... + z_8 c_8, z_0 in [-6, 6] (widened from the pre-registered [-3, 3], since the manager\'s point has z_0 = 4) and z_1..z_8 in [-%d, %d] (%d points, chunks of 200000). Kept: N(1 - Z) + N(1 + Z) = +-2, both |N| in (1, 148877) (the band F_2^3), verified exactly (resultant with T^2(x) + 1).'
        % (r, r, 13 * 7 ** 8))
    members = [107, 109, 269, 271, 431, 433, 1997, 1999, 809, 811, 1619, 1621, 2267, 2269, 2591, 2593]
    pts, gens = box_search(S, r, 148877, members, r0=r0)
    ver = verify_points(S, pts)
    say('Points kept: %d (floats), %d exact.' % (len(pts), len(ver))); say()
    report_points(S, ver, 2809, 148877, None)
    say()
    say('Generators found in the box (|N(1 - Z)| = p), first one per member:')
    for p in members:
        say('- %d: %s' % (p, gens.get(p, ['none'])[0]))
    with open(os.path.join(HERE, 'session151a_gens2.txt'), 'w', encoding='utf-8') as f:
        for p in members:
            if p in gens:
                f.write('%d %s\n' % (p, ' '.join(map(str, gens[p][0]))))
    save('box2')


def mode_twist2():
    say('# Session 151: EW (=>) at level 2, unit twists (session151a.py twist2)'); say()
    S = setup(2)
    gens = {}
    with open(os.path.join(HERE, 'session151a_gens2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            gens[a[0]] = [a[1:]]
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    pairs = [(107, 109), (269, 271), (431, 433), (1997, 1999), (809, 811), (1619, 1621), (2267, 2269), (2591, 2593)]
    say('Level-2 window twins: 18 (107, 109), 45 (269, 271), 72 (431, 433), 333 (1997, 1999); level >= 3 (reading): 135 (809, 811), 270 (1619, 1621), 378 (2267, 2269), 432 (2591, 2593).')
    say('Every element of norm +-p is sigma(alpha) u (p splits completely, class number 1); the Galois group carries solutions to solutions, so one generator per p and all units cover every solution up to conjugation. The search is complete inside the exponent box.')
    say()
    twist(S, gens, pairs, R=R)
    save('twist2')


# ---------------------------------------------------------------- lines
def mode_lines():
    say('# Session 151: lines through the found points (session151a.py lines)'); say()
    S = setup(2); n = 9; th = sp.Poly(x, x)
    pts = [[int(a) for a in s.split(',')] for s in sys.argv[2:]]
    for z in pts:
        Z = poly_of(S, z)
        g = math.gcd(*z)
        W = poly_of(S, [a // g for a in z])
        cp = charpoly(S, W).all_coeffs(); e = [(-1) ** k * int(cp[k]) for k in range(n + 1)]
        say('## Z = %s = %d * W; e_k(W) = %s' % (z, g, e))
        if all(e[k] == 0 for k in (2, 4, 6, 8)):
            say('On a line: c(m) = -(e_1 m + e_3 m^3 + ... + e_9 m^9); members c(m) -+ 1.')
            say('| m | 6y = |c(m)| | y | level | 6y - 1 | 6y + 1 | twin | all-deep at 2 |'); say('|---|---|---|---|---|---|---|---|')
            for mm in range(1, 13):
                c = -sum(e[k] * mm ** k for k in range(1, n + 1, 2))
                if c % 6:
                    continue
                y = abs(c) // 6
                a, b = 6 * y - 1, 6 * y + 1
                say('| %d | %d | %d | %d | %s | %s | %s | %s |' % (mm, abs(c), y, v3(y), fac(a), fac(b), sp.isprime(a) and sp.isprime(b),
                                                              alldeep(a, 54) and alldeep(b, 54)))
        else:
            say('Not on a line: the even e_k of W are not all zero; D(mW) = 2 + 2 sum_j m^(2j) e_(2j)(W):')
            for mm in range(-3, 4):
                say('- m = %d: D = %d' % (mm, 2 + 2 * sum(mm ** k * e[k] for k in (2, 4, 6, 8))))
        say()
    save('lines')


if __name__ == '__main__':
    {'form': mode_form, 'lin': mode_lin, 'v1': mode_v1, 'box2': mode_box2, 'twist2': mode_twist2, 'lines': mode_lines}[sys.argv[1]]()
