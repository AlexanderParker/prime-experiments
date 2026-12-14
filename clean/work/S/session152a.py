# Session 152, line S: lines inside A_v through the window points (v = 1, 2).
# A line: Z_0 + mV with D(Z_0 + mV) = N(1 - Z_0 - mV) + N(1 + Z_0 + mV) = 2 for every m (Z = X / theta).
# Modes: v1, pts, lines [r3].  Uses session151a.py (same folder) for the field set-up.
import os, sys, math
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1

x, mm = sp.symbols('x m')
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def save(name):
    with open(os.path.join(HERE, 'session152a_%s.txt' % name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


def line_poly(S, z0, V):
    """exact c(m): N(1 - Z0 - mV) = c(m) + 1 ... returns (P_minus(m), P_plus(m)) = (N(1 - Z0 - mV), N(1 + Z0 + mV))."""
    Z0 = s1.poly_of(S, z0); Vp = s1.poly_of(S, V)
    m = S['m'].as_expr()
    a = sp.expand(sp.resultant(m, (1 - Z0).as_expr() - mm * Vp.as_expr(), x))
    b = sp.expand(sp.resultant(m, (1 + Z0).as_expr() + mm * Vp.as_expr(), x))
    return a, b


def window_points(S, r, r0, window):
    pts, _ = s1.box_search(S, r, window, [], r0=r0)
    ver = s1.verify_points(S, pts)
    return ver


def even_e_zero(S, z):
    g = math.gcd(*z)
    W = [a // g for a in z]
    cp = s1.charpoly(S, s1.poly_of(S, W)).all_coeffs()
    e = [(-1) ** k * int(cp[k]) for k in range(S['n'] + 1)]
    return g, W, e, all(e[k] == 0 for k in range(2, S['n'], 2))


def twins_on(c, ms, Nv, window, band):
    rows = []
    for k in ms:
        cv = int(c.subs(mm, k))
        if cv % 6 or cv == 0:
            continue
        y = abs(cv) // 6
        a, b = 6 * y - 1, 6 * y + 1
        if sp.isprime(a) and sp.isprime(b):
            where = 'window' if b < window else ('band' if b < band else 'beyond')
            rows.append('m = %d: y = %d (level %d, %s)' % (k, y, s1.v3(y), where))
    return rows


# ---------------------------------------------------------------- v1
def mode_v1():
    say('# Session 152: level 1, the lines through the window points (session152a.py v1)'); say()
    S = s1.setup(1); r = 30
    ver = window_points(S, r, r, 289)
    ver.append(([-35, 25, -15], None, None, None))  # the 45 point of the S151 unit twist
    say('Box: Z in [-30, 30]^3 (c-basis), plus the point Z = (-35, 25, -15) of 45 (S151 unit twist). All window points of A_1 (both members below 289).')
    say()
    say('| members | y | Z_0 | line through 0: Z_0 = g W | c(m) = -(e_1 m + e_3 m^3) of W | twins on the line, |m| <= 12 |')
    say('|---|---|---|---|---|---|')
    lines_seen = {}
    for z, A, Bn, y in ver:
        Zp = s1.poly_of(S, z)
        A = s1.norm(S, 1 - Zp); Bn = s1.norm(S, 1 + Zp)
        y = s1.twin_info(abs(A), abs(Bn))
        g, W, e, ok = even_e_zero(S, z)
        c = sp.expand(-(e[1] * mm + e[3] * mm ** 3))
        key = tuple(sorted([tuple(W), tuple(-a for a in W)]))
        tw = twins_on(c, range(1, 13), 18, 289, 4913)
        lines_seen.setdefault(key, set()).add(y)
        say('| %d, %d | %s | %s | g = %d, W = %s, e_2 = %d | %s | %s |' % (abs(A), abs(Bn), y, z, g, W, e[2], sp.factor(c), '; '.join(tw) or 'none'))
    say()
    say('Distinct lines (W up to sign): %d; columns per line: %s' % (len(lines_seen), sorted([sorted(str(a) for a in v) for v in lines_seen.values()])))
    # L1: lines off 0 through each window point, V in [-8, 8]^3
    say()
    say('## L1: lines through each window point with V in [-8, 8]^3 (exact check of D(Z_0 + mV) = 2 for m = -4..4)')
    E = S['E']; R = 8; base = 2 * R + 1
    idx = np.arange(base ** 3); Vs = np.stack([(idx // base ** k) % base - R for k in range(3)], axis=1)
    Vs = Vs[np.any(Vs != 0, axis=1)]
    Ve = Vs @ E.T
    say('| Z_0 | directions V found (primitive, up to sign) | all parallel to Z_0 |'); say('|---|---|---|')
    for z, A, Bn, y in ver:
        z0e = np.array(z) @ E.T
        ok = np.ones(len(Vs), bool)
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            P = np.prod(1 - z0e - k * Ve, axis=1) + np.prod(1 + z0e + k * Ve, axis=1)
            ok &= np.abs(P - 2) < 1e-6 * (1 + np.abs(np.prod(1 - z0e - k * Ve, axis=1)))
        found = set()
        for V in Vs[ok]:
            g = math.gcd(*[int(a) for a in V]); Vp = tuple(int(a) // g for a in V)
            if Vp < tuple(-a for a in Vp):
                Vp = tuple(-a for a in Vp)
            found.add(Vp)
        par = all(np.linalg.matrix_rank(np.array([z, list(f)])) == 1 for f in found)
        say('| %s | %s | %s |' % (z, sorted(found), par))
    save('v1')


# ---------------------------------------------------------------- pts
def mode_pts():
    say('# Session 152: all level-2 window points of the S151 box (session152a.py pts)'); say()
    S = s1.setup(2)
    ver = window_points(S, 3, 6, 2809)
    say('Box: z_0 in [-6, 6], z_1..z_8 in [-3, 3]; both members below 2809; exact. Points: %d.' % len(ver)); say()
    by = {}
    for z, A, Bn, y in ver:
        by.setdefault((min(abs(A), abs(Bn)), max(abs(A), abs(Bn))), []).append((z, A, Bn, y))
    E = S['E']
    say('| members | y | level | points | points on a line through 0 (even e_k of Z/g all zero) |'); say('|---|---|---|---|---|')
    with open(os.path.join(HERE, 'session152a_pts2.txt'), 'w', encoding='utf-8') as f:
        for key in sorted(by):
            L = by[key]
            Zs = np.array([p[0] for p in L])
            g = np.gcd.reduce(np.abs(Zs), axis=1)
            e = s1.esym((Zs / g[:, None]) @ E.T)
            on0 = np.all(np.abs(e[:, [2, 4, 6, 8]]) < 0.5, axis=1)
            exact = 0
            for i in np.where(on0)[0]:
                exact += even_e_zero(S, L[i][0])[3]
            y = L[0][3]
            say('| %d = %s, %d = %s | %s | %s | %d | %d |' % (key[0], s1.fac(key[0]), key[1], s1.fac(key[1]), y or '-', s1.v3(y) if y else '-', len(L), exact))
            for z, A, Bn, yy in L:
                f.write('%d %d %s\n' % (A, Bn, ' '.join(map(str, z))))
    save('pts')


# ---------------------------------------------------------------- lines
def mode_lines():
    r3 = len(sys.argv) > 2 and sys.argv[2] == 'r3'
    say('# Session 152: lines inside A_2 through level-2 window points (session152a.py lines%s)' % (' r3' if r3 else '')); say()
    S = s1.setup(2); E = S['E']; n = 9
    cols = {}
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            A, Bn, z = a[0], a[1], a[2:]
            y = s1.twin_info(abs(A), abs(Bn))
            if y:
                cols.setdefault(y, []).append(z)
    per = 1 if r3 else 12
    R = 3 if r3 else 2; total = (2 * R + 1) ** n
    say('Columns: %s. Points per column: up to %d (smallest max |z_i|). Directions: V in [-%d, %d]^9 (%d).' % (sorted(cols), per, R, R, total))
    say('Filter: D(Z_0 + kV) = 2 for k = +-1 (relative tolerance 1e-7), then k = +-2, +-3, +-4; exact check of D(Z_0 + mV) = 2 as a polynomial in m.')
    say()
    say('| y | level | Z_0 (c-basis) | float candidates | exact lines (V, up to sign) |'); say('|---|---|---|---|---|')
    found_lines = []
    for y in sorted(cols):
        pts = sorted(cols[y], key=lambda z: (max(abs(a) for a in z), sum(abs(a) for a in z)))[:per]
        for z in pts:
            cands, exact, fl = search_lines(S, z, R)
            found_lines += [(y,) + f for f in fl]
            say('| %d | %d | %s | %d | %s |' % (y, s1.v3(y), z, len(cands), exact or 'none'))
    say()
    report_lines(found_lines)
    save('lines' + ('_r3' if r3 else ''))


def report_lines(found_lines):
    if found_lines:
        say('## The lines found')
        say('| y | Z_0 | V | N(1 - Z_0 - mV) (factored) | twins on the line, |m| <= 8 |'); say('|---|---|---|---|---|')
        for y, z, v, a, b in found_lines:
            tw = []
            for k in range(-8, 9):
                A = int(a.subs(mm, k)); Bv = int(b.subs(mm, k))
                yy = s1.twin_info(abs(A), abs(Bv))
                if yy and sp.isprime(abs(A)) and sp.isprime(abs(Bv)):
                    tw.append('m = %d: y = %d (level %d)' % (k, yy, s1.v3(yy)))
            say('| %s | %s | %s | %s | %s |' % (y, z, v, sp.factor(a), '; '.join(tw)))
    else:
        say('No line inside A_2 through any searched point with V in the box.')


def search_lines(S, z, R):
    E = S['E']; n = S['n']; base = 2 * R + 1; total = base ** n; pw = base ** np.arange(n)
    if True:
        if True:
            z0e = np.array(z, dtype=float) @ E.T
            cands = []
            for s in range(0, total, 200000):
                idx = np.arange(s, min(total, s + 200000), dtype=np.int64)
                V = (idx[:, None] // pw) % base - R
                Ve = V @ E.T
                ok = np.ones(len(V), bool)
                for k in (1, -1, 2, -2, 3, -3, 4, -4):
                    a = np.prod(1 - z0e - k * Ve, axis=1); b = np.prod(1 + z0e + k * Ve, axis=1)
                    ok &= np.abs(a + b - 2) < 1e-7 * (np.abs(a) + np.abs(b)) + 1e-6
                    if not ok.any():
                        V = V[:0]
                        break
                    V = V[ok]; Ve = Ve[ok]; ok = ok[ok]
                for v in V:
                    if any(v):
                        cands.append([int(u) for u in v])
            exact = []; fl = []
            seen = set()
            for v in cands:
                key = tuple(v) if tuple(v) > tuple(-a for a in v) else tuple(-a for a in v)
                if key in seen:
                    continue
                seen.add(key)
                a, b = line_poly(S, z, list(key))
                if sp.expand(a + b - 2) == 0:
                    exact.append(list(key))
                    fl.append((z, list(key), a, b))
    return cands, exact, fl


def mode_gate():
    say('# Session 152: gate of the line search on points of the towers (session152a.py gate)'); say()
    S = s1.setup(2)
    Wp = [1, -1, -1, 0, 0, 1, 1, -1, -1]
    thinv = [-1, 0, 1, 0, -1, 0, 1, 0, -1]
    say('| Z_0 | float candidates | exact lines (V, up to sign) |'); say('|---|---|---|')
    for z in ([2 * a for a in Wp], [3 * a for a in thinv], [-a for a in Wp]):
        cands, exact, fl = search_lines(S, z, 2)
        say('| %s | %d | %s |' % (z, len(cands), exact or 'none'))
    save('gate')


# ---------------------------------------------------------------- towers check of LC
def mode_lc():
    say('# Session 152: LC on the towers (session152a.py lc)'); say()
    for v in (1, 2):
        S = s1.setup(v)
        thinv = sp.Poly(sp.invert(x, S['m'].as_expr(), x), x)
        for name, W in (('T', thinv),) + ((('S', s1.poly_of(S, [1, 0, -1])),) if v == 1 else (('S', s1.poly_of(S, [1, -1, -1, 0, 0, 1, 1, -1, -1])),)):
            for base in (0, 2):
                z0 = s1.ccoords(S, (base * W).rem(S['m']))
                a, b = line_poly(S, z0, s1.ccoords(S, W))
                # r = (1 - Z0)/V, s = r - 2/V: characteristic polynomials
                Vinv = sp.Poly(sp.invert(W.as_expr(), S['m'].as_expr(), x), x)
                r = ((1 - base * W) * Vinv).rem(S['m'])
                s_ = (r - 2 * Vinv).rem(S['m'])
                cr = s1.charpoly(S, r).all_coeffs(); cs = s1.charpoly(S, s_).all_coeffs()
                say('- v = %d, line %s through Z_0 = %d W: D(m) = %s; char. polys of r, s equal except the constant: %s (constants %s, %s)'
                    % (v, name, base, sp.expand(a + b), cr[:-1] == cs[:-1], cr[-1], cs[-1]))
    save('lc')


if __name__ == '__main__':
    {'v1': mode_v1, 'pts': mode_pts, 'lines': mode_lines, 'lc': mode_lc, 'gate': mode_gate}[sys.argv[1]]()
