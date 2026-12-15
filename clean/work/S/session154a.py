# Session 154, line S: the slice Sigma_2 of A_2 (z_3 = z_6 = 0) through the relative norm K_2 -> K_1.
# Z = z + gamma, z in K_1 (coordinates z_0, z_3, z_6), gamma = sum z_k c_k (3 not dividing k).
# N_(K2/K1)(1 +- Z) = sigma +- delta, sigma = 1 + 3z^2 + p, delta = z^3 + 3z + p z + q, t^3 + p t - q the relative
# characteristic polynomial of gamma (p = -3 n, n = g g-bar; q = eta g^3 + conj).
# Modes: gate (the 108 slice rows), rand (RN at random Z; RC and RCR1 at random relative-cone points).
import os, sys, math, cmath, itertools
from fractions import Fraction
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1
import session153a as s3

x = sp.symbols('x')
OUT = []
W = cmath.exp(2j * math.pi / 3)


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def save(name):
    with open(os.path.join(HERE, 'session154a_%s.txt' % name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


# K_1 classes of the level-2 embeddings, each with its three relative conjugates j, j + 9, j + 18 (j = 1 mod 3)
CLASSES = [(1, [1, 10, 19]), (2, [7, 16, 25]), (4, [4, 13, 22])]   # (k1, js); theta_1 -> 2cos(2 pi k1 / 9)
ETA_K = {1: 1, 2: 7, 4: 4}                                         # eta = exp(2 pi i ETA_K / 9) in that class


def emb2(z, j):
    return z[0] + sum(z[k] * 2 * math.cos(2 * math.pi * j * k / 27) for k in range(1, 9))


def E1rows():
    return np.array([[1.0, 2 * math.cos(2 * math.pi * k1 / 9), 2 * math.cos(4 * math.pi * k1 / 9)] for k1, _ in CLASSES])


def to_O1(vals):
    # values at the three K_1 classes -> level-1 c-basis (1, c_1, c_2) = (1, c_3, c_6) of K_2
    v = np.linalg.solve(E1rows(), np.array(vals))
    r = [int(round(a)) for a in v]
    assert max(abs(a - b) for a, b in zip(v, r)) < 1e-6, v
    return r


def pq_of(z):
    gam = [0 if k % 3 == 0 else z[k] for k in range(9)]
    ps, qs, zs, gs = [], [], [], []
    for k1, js in CLASSES:
        g = [emb2(gam, j) for j in js]
        ps.append(g[0] * g[1] + g[0] * g[2] + g[1] * g[2]); qs.append(g[0] * g[1] * g[2])
        zs.append(z[0] + z[3] * 2 * math.cos(2 * math.pi * k1 / 9) + z[6] * 2 * math.cos(4 * math.pi * k1 / 9))   # c_3, c_6 at the class of k1
        xi = cmath.exp(2j * math.pi * js[0] / 27)
        gs.append(sum(W ** (-k) * g[k] for k in range(3)) / (3 * xi))
    return ps, qs, zs, gs


def kmul(S1, a, b):
    return s1.ccoords(S1, (s1.poly_of(S1, a) * s1.poly_of(S1, b)).rem(S1['m']))


def add(*vs):
    return [sum(t) for t in zip(*vs)]


def scal(c, v):
    return [c * a for a in v]


def gcoords(S2):
    # exact (g_0, g_1) in K_1 with gamma = g_0 theta + g_1 tau(theta), tau(theta) = c_10 = -c_1 - c_8
    th = s1.poly_of(S2, [0, 1, 0, 0, 0, 0, 0, 0, 0]); tt = s1.poly_of(S2, [0, -1, 0, 0, 0, 0, 0, 0, -1])
    cols = []
    for base in (th, tt):
        for e in ([1] + [0] * 8, [0, 0, 0, 1, 0, 0, 0, 0, 0], [0] * 6 + [1, 0, 0]):
            cols.append(s1.ccoords(S2, (s1.poly_of(S2, e) * base).rem(S2['m'])))
    M = sp.Matrix(cols).T
    return M


def gate():
    say('# Session 154: the 108 slice rows of session152a_pts2.txt (z_3 = z_6 = 0), session154a.py gate'); say()
    S1 = s1.setup(1); S2 = s1.setup(2); M1 = s3.mulmats(S1)
    rows = []
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            if a[2 + 3] == 0 and a[2 + 6] == 0:
                rows.append((a[0], a[1], a[2:]))
    say('Rows with z_3 = z_6 = 0: %d.' % len(rows))
    say('Columns: p, q, sigma, delta in the level-1 c-basis (1, c_3, c_6); members N_1(sigma - delta), N_1(sigma + delta)')
    say('against the row (N_2(1 - Z), N_2(1 + Z)); g = g_0 + g_1 omega exact; n = N(g) against -p/3; eta g^3 + conj against q')
    say('(floats); delta in A_1 (exact) and its CE1 form d phi_eps(beta).')
    say()
    say('| members (row) | Z (c-basis) | z_0 | p | q | sigma | delta | N_1(sigma - delta), N_1(sigma + delta) | RN | g_0 | g_1 | n = -p/3 | q = eta g^3 + conj | delta in A_1 | delta = d phi_eps(beta) |')
    say('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    M = gcoords(S2); Msub = M.extract([k for k in range(9) if k % 3], list(range(6)))
    bad = 0; sig1 = 0; orbit = {}
    for A, B, z in rows:
        ps, qs, zs, gs = pq_of(z)
        p = to_O1(ps); q = to_O1(qs); z0 = z[0]
        sigma = add([1 + 3 * z0 * z0, 0, 0], p)
        delta = add([z0 ** 3 + 3 * z0, 0, 0], scal(z0, p), q)
        Nm = s1.norm(S1, s1.poly_of(S1, add(sigma, scal(-1, delta)))); Np = s1.norm(S1, s1.poly_of(S1, add(sigma, delta)))
        rn = (Nm == A and Np == B); bad += (not rn)
        sol = Msub.solve(sp.Matrix([z[k] for k in range(9) if k % 3]))
        g0 = [sp.nsimplify(u) for u in sol[0:3]]; g1 = [sp.nsimplify(u) for u in sol[3:6]]
        # n = g0^2 - g0 g1 + g1^2 in K_1 (rational coordinates)
        P = lambda v: sum(sp.Rational(v[i]) * S1['basis'][i] for i in range(3))
        nn = ((P(g0) ** 2 - P(g0) * P(g1) + P(g1) ** 2).rem(S1['m']))
        ncoord = list(S1['Binv'] * sp.Matrix([nn.as_expr().coeff(x, i) if i else nn.as_expr().subs(x, 0) for i in range(3)]))
        nok = [sp.nsimplify(u) for u in ncoord] == [sp.Rational(-a, 3) for a in p]
        qok = all(abs((cmath.exp(2j * math.pi * ETA_K[k1] / 9) * gs[i] ** 3 + (cmath.exp(2j * math.pi * ETA_K[k1] / 9) * gs[i] ** 3).conjugate()) - qs[i]) < 1e-6 * (1 + abs(qs[i]))
                  for i, (k1, js) in enumerate(CLASSES))
        inA1 = s3.E_exact(M1, delta) == 0
        rep = s3.eis_rep(delta) if inA1 and any(delta) else None
        sig1 += (sigma == [1, 0, 0])
        key = (min(abs(A), abs(B)), max(abs(A), abs(B)))
        orbit.setdefault(key, set()).add(tuple(delta))
        repstr = ('%d phi_%s(%s), N(beta) = %d' % (rep[0], rep[1], s3.estr(rep[2]), s3.enorm(rep[2]))) if rep else '-'
        say('| %d, %d | %s | %d | %s | %s | %s | %s | %d, %d | %s | %s | %s | %s | %s | %s | %s |' % (
            A, B, z, z0, p, q, sigma, delta, Nm, Np, rn, g0, g1, nok, qok, inA1, repstr))
    say()
    say('RN failures: %d of %d. Rows with sigma = 1: %d of %d.' % (bad, len(rows), sig1, len(rows)))
    say()
    say('## The points delta of A_1, by twin pair (all rows)')
    say('| members | y | distinct delta (level-1 c-basis) | e_2(delta) = 0 for all |'); say('|---|---|---|---|')
    for key in sorted(orbit):
        y = s1.twin_info(key[0], key[1])
        ds = sorted(orbit[key])
        say('| %d = %s, %d = %s | %s | %s | %s |' % (key[0], s1.fac(key[0]), key[1], s1.fac(key[1]), y or '-', [list(d) for d in ds],
                                               all(s3.E_exact(M1, list(d)) == 0 for d in ds)))
    say()
    # the A_1 points recorded for these columns (S152 3.5, S153 CE1)
    say('## Recorded A_1 points of the columns (S152 3.5, S153): members and whether they appear among the delta, up to the level-1 Galois action and sign')
    gal = lambda d: [d, s1.ccoords(S1, s1.poly_of(S1, d).compose(S1['basis'][2]).rem(S1['m']))]
    def orbit1(d):
        out = set(); cur = d
        for _ in range(3):
            out.add(tuple(cur)); out.add(tuple(-a for a in cur))
            cur = s1.ccoords(S1, s1.poly_of(S1, cur).compose(S1['basis'][2]).rem(S1['m']))
        return out
    for name, d in (('18', [-28, 20, -12]), ('45', [-35, 25, -15]), ('135', [-19, -21, -16])):
        Zp = s1.poly_of(S1, d)
        mem = (s1.norm(S1, 1 - Zp), s1.norm(S1, 1 + Zp))
        ob = orbit1(d)
        hit = [list(t) for key in orbit for t in orbit[key] if t in ob]
        say('- %s: %s, members %s; deltas of the slice in its orbit: %s' % (name, d, mem, hit or 'none'))
    save('gate')


def rand():
    say('# Session 154: RN at random Z; RC and RCR1 at random relative-cone points (session154a.py rand)'); say()
    S1 = s1.setup(1); S2 = s1.setup(2)
    rng = np.random.default_rng(154)
    bad = 0
    for _ in range(10):
        z = [int(a) for a in rng.integers(-3, 4, size=9)]
        ps, qs, zs, gs = pq_of(z)
        zz = [z[0], z[3], z[6]]
        p = to_O1(ps); q = to_O1(qs)
        zsq = kmul(S1, zz, zz); zcu = kmul(S1, zsq, zz); pz = kmul(S1, p, zz)
        sigma = add([1, 0, 0], scal(3, zsq), p); delta = add(zcu, scal(3, zz), pz, q)
        Zp = s1.poly_of(S2, z)
        ok = s1.norm(S1, s1.poly_of(S1, add(sigma, delta))) == s1.norm(S2, 1 + Zp) and \
             s1.norm(S1, s1.poly_of(S1, add(sigma, scal(-1, delta)))) == s1.norm(S2, 1 - Zp)
        bad += (not ok)
    say('RN with z in K_1 general (sigma = 1 + 3z^2 + p, delta = z^3 + 3z + pz + q), 10 random Z in [-3, 3]^9, exact norms: failures %d.' % bad)
    # relative cone: z = d N(beta), g = d eps beta^2, per K_1 class with eta = exp(2 pi i k / 9), omega = exp(2 pi i / 3)
    badc = 0; badr = 0; tot = 0; rows = []
    for trial in range(40):
        b = [int(a) for a in rng.integers(-2, 3, size=6)]
        if not any(b):
            continue
        d = int(rng.choice([-2, -1, 1, 2, 3])); e = int(rng.integers(0, 6)); sgn = 1 if e < 3 else -1
        eps = sgn * W ** (e % 3)
        tot += 1
        vals2 = {}; Nm1 = 1; Np1 = 1; okr = True
        for k1, js in CLASSES:
            eta = cmath.exp(2j * math.pi * ETA_K[k1] / 9)
            beta = sum(b[i] * eta ** i for i in range(6))
            Nb = abs(beta) ** 2
            zc = d * Nb; g = d * eps * beta ** 2
            for kk, j in enumerate(js):
                xi = cmath.exp(2j * math.pi * j / 27)
                vals2[j] = zc + (g * xi + (g * xi).conjugate()).real
            q = (eta * g ** 3 + (eta * g ** 3).conjugate()).real
            delta = 3 * zc - 2 * zc ** 3 + q
            Nm1 *= (1 - delta); Np1 *= (1 + delta)
            # RCR1: -delta = A d^3 - 3 N d, A = |beta^3 - sgn eta-bar beta-bar^3|^2, sgn the sign class of eps
            A = abs(beta ** 3 - sgn * eta.conjugate() * beta.conjugate() ** 3) ** 2
            mu = cmath.exp(2j * math.pi * ETA_K[k1] / 9 * 5)  # mu^2 = eta (eta of order 9: (eta^5)^2 = eta^10 = eta)
            X = (mu * beta ** 3 + (mu * beta ** 3).conjugate()).real
            Y = ((mu * beta ** 3 - (mu * beta ** 3).conjugate()) / cmath.sqrt(-3)).real
            okr &= abs(-delta - (A * d ** 3 - 3 * Nb * d)) < 1e-7 * (1 + abs(delta))
            okr &= abs(X * X + 3 * Y * Y - 4 * Nb ** 3) < 1e-7 * (1 + Nb ** 3)
            okr &= abs(A - (3 * Y * Y if sgn == 1 else X * X)) < 1e-7 * (1 + A)
        P = 1; Pm = 1
        for j in vals2:
            P *= (1 + vals2[j]); Pm *= (1 - vals2[j])
        ok = abs(P - Np1) < 1e-7 * (1 + abs(P)) and abs(Pm - Nm1) < 1e-7 * (1 + abs(Pm))
        badc += (not ok); badr += (not okr)
        if len(rows) < 6:
            rows.append('| %s | %d | %s | %.6g, %.6g | %.6g, %.6g | %s | %s |' % (b, d, ('+' if sgn > 0 else '-') + 'w^%d' % (e % 3), Pm, P, Nm1, Np1, ok, okr))
    say('RC: N_2(1 +- Z) = N_1(1 +- delta), delta = 3z - 2z^3 + q, at %d random (beta in Z[zeta_9] with coefficients in [-2, 2], d, eps), floats: failures %d.' % (tot, badc))
    say('RCR1: -delta = A d^3 - 3N d, A = 3Y^2 for eps in {1, w, w^2}, X^2 for eps in -{1, w, w^2} (mu^2 = eta), X^2 + 3Y^2 = 4N^3, in every K_1 class: failures %d.' % badr)
    say()
    say('| beta (powers of zeta_9) | d | eps | N_2(1 - Z), N_2(1 + Z) | N_1(1 - delta), N_1(1 + delta) | RC | RCR1 |'); say('|---|---|---|---|---|---|---|')
    for r in rows:
        say(r)
    save('rand')


def unit():
    say('# Session 154: SNF\', sigma a unit of norm 1 and delta/sigma on A_1 (session154a.py unit)'); say()
    S1 = s1.setup(1); M1 = s3.mulmats(S1)
    seen = {}
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            A, B, z = a[0], a[1], a[2:]
            if z[3] or z[6]:
                continue
            ps, qs, zs, gs = pq_of(z)
            p = to_O1(ps); q = to_O1(qs); z0 = z[0]
            sigma = add([1 + 3 * z0 * z0, 0, 0], p)
            delta = add([z0 ** 3 + 3 * z0, 0, 0], scal(z0, p), q)
            seen.setdefault((tuple(sigma), tuple(delta)), []).append((A, B, z))
    say('Distinct (sigma, delta) over the 108 rows: %d.' % len(seen)); say()
    say('| members | rows | sigma | N_1(sigma) | delta | w = delta / sigma | w integral | E_1(w) = 0 (w in A_1) | N_1(1 - w), N_1(1 + w) | w = d phi_eps(beta) |')
    say('|---|---|---|---|---|---|---|---|---|---|')
    mp = S1['m'].as_expr()
    for (sg, dl), L in sorted(seen.items(), key=lambda t: (min(abs(t[1][0][0]), abs(t[1][0][1])), t[0])):
        sg = list(sg); dl = list(dl)
        Ns = s1.norm(S1, s1.poly_of(S1, sg))
        inv = sp.invert(s1.poly_of(S1, sg).as_expr(), mp, x)
        wpoly = sp.rem(sp.expand(inv * s1.poly_of(S1, dl).as_expr()), mp, x)
        wc = list(S1['Binv'] * sp.Matrix([sp.expand(wpoly).coeff(x, i) if i else sp.expand(wpoly).subs(x, 0) for i in range(3)]))
        integral = all(sp.nsimplify(u).is_integer for u in wc)
        if integral:
            w = [int(u) for u in wc]
            inA = s3.E_exact(M1, w) == 0
            Wp = s1.poly_of(S1, w)
            mem = '%d, %d' % (s1.norm(S1, 1 - Wp), s1.norm(S1, 1 + Wp))
            rep = s3.eis_rep(w) if inA and any(w) else None
            repstr = ('%d phi_%s(%s), N(beta) = %d' % (rep[0], rep[1], s3.estr(rep[2]), s3.enorm(rep[2]))) if rep else '-'
        else:
            w = [sp.nsimplify(u) for u in wc]; inA = '-'; mem = '-'; repstr = '-'
        A, B, z = L[0]
        say('| %d, %d | %d | %s | %d | %s | %s | %s | %s | %s | %s |' % (A, B, len(L), sg, Ns, dl, w, integral, inA, mem, repstr))
    save('unit')


def kdiv(S1, a, b):
    mp = S1['m'].as_expr()
    inv = sp.invert(s1.poly_of(S1, b).as_expr(), mp, x)
    w = sp.expand(sp.rem(sp.expand(inv * s1.poly_of(S1, a).as_expr()), mp, x))
    return [sp.nsimplify(u) for u in S1['Binv'] * sp.Matrix([w.coeff(x, i) if i else w.subs(x, 0) for i in range(3)])]


def gal1(S1, d):
    return s1.ccoords(S1, s1.poly_of(S1, d).compose(S1['basis'][2]).rem(S1['m']))


def e2_1(w):
    return 3 * (w[0] ** 2 - w[1] ** 2 + w[1] * w[2] - w[2] ** 2)


def mapmode():
    say('# Session 154: SQ on the slice rows, RCW on every window point, MAP to the A_1 points (session154a.py map)'); say()
    S1 = s1.setup(1); S2 = s1.setup(2)
    allrows = []
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            allrows.append((a[0], a[1], a[2:]))
    # RCW and SQ
    badsq = 0; nsl = 0; per = {}
    slice_X = []
    for A, B, z in allrows:
        ps, qs, zs, gs = pq_of(z)
        p = to_O1(ps); q = to_O1(qs); zz = [z[0], z[3], z[6]]
        zsq = kmul(S1, zz, zz); zcu = kmul(S1, zsq, zz)
        sigma = add([1, 0, 0], scal(3, zsq), p); delta = add(zcu, scal(3, zz), kmul(S1, p, zz), q)
        Ns = s1.norm(S1, s1.poly_of(S1, sigma))
        key = (min(abs(A), abs(B)), max(abs(A), abs(B)))
        r = per.setdefault(key, [0, 0, 0, set()])
        r[0] += 1; r[1] += (sigma == [1, 0, 0]); r[2] += (abs(Ns) == 1); r[3].add(Ns)
        if z[3] == 0 and z[6] == 0:
            nsl += 1
            w = kdiv(S1, delta, sigma)
            badsq += (e2_1(w) != sp.Rational(1 - Ns, Ns))
            slice_X.append((A, B, z, add(sigma, delta), add(sigma, scal(-1, delta))))
    say('SQ on the %d slice rows: e_2(delta/sigma) = (1 - N_1(sigma))/N_1(sigma) exactly: failures %d.' % (nsl, badsq)); say()
    say('## RCW: sigma for every window point of the S151 box (z in K_1 general)')
    say('| members | y | points | sigma = 1 | sigma a unit | distinct N_1(sigma) (at most 12 shown, smallest first) |'); say('|---|---|---|---|---|---|')
    for key in sorted(per):
        r = per[key]; y = s1.twin_info(key[0], key[1])
        vals = sorted(r[3], key=abs)
        say('| %d, %d | %s | %d | %d | %d | %s%s |' % (key[0], key[1], y or '-', r[0], r[1], r[2], vals[:12], ' ... (%d values)' % len(vals) if len(vals) > 12 else ''))
    say()
    # MAP
    say('## MAP: sigma + delta = u_+ g(1 + Y), sigma - delta = u_- g\'(1 - Y), Y an A_1 point of the column (orbit of the recorded point under Galois and sign), u_+- units')
    rec = {18: [-28, 20, -12], 45: [-35, 25, -15], 135: [-19, -21, -16]}
    def orb(d):
        out = []; cur = d
        for _ in range(3):
            out.append(cur); out.append([-a for a in cur]); cur = gal1(S1, cur)
        return out
    def isunit(a, b):
        w = kdiv(S1, a, b)
        if not all(u.is_integer for u in w):
            return None
        w = [int(u) for u in w]
        return w if abs(s1.norm(S1, s1.poly_of(S1, w))) == 1 else None
    def gpow(d, k):
        for _ in range(k):
            d = gal1(S1, d)
        return d
    say('| members | Z (c-basis) | Y | g for + (sigma + delta / g(1 + Y) a unit) | g\' for - | one g for both | u_+, u_- (first match) |')
    say('|---|---|---|---|---|---|---|')
    same_all = True; any_all = True
    for A, B, z, Xp, Xm in slice_X:
        y = s1.twin_info(abs(A), abs(B))
        if y not in rec:
            continue
        found = []
        for Y in orb(rec[y]):
            onep = add([1, 0, 0], Y); onem = add([1, 0, 0], scal(-1, Y))
            gp = [k for k in range(3) if isunit(Xp, gpow(onep, k))]
            gm = [k for k in range(3) if isunit(Xm, gpow(onem, k))]
            if gp and gm:
                both = sorted(set(gp) & set(gm))
                up = isunit(Xp, gpow(onep, gp[0])); um = isunit(Xm, gpow(onem, gm[0]))
                found.append((Y, gp, gm, both, up, um))
        if not found:
            any_all = False
            say('| %d, %d | %s | none | - | - | - | - |' % (A, B, z)); continue
        same = any(fd[3] for fd in found); same_all &= same
        Y, gp, gm, both, up, um = next((fd for fd in found if fd[3]), found[0])
        say('| %d, %d | %s | %s | %s | %s | %s | %s, %s |' % (A, B, z, Y, gp, gm, both or 'no', up, um))
    say()
    say('Every row of 18, 45, 135 has a match: %s. One g for both members on every row: %s.' % (any_all, same_all))
    save('map')


def rcwmode():
    say('# Session 154: the window points of A_2 with sigma a unit, and their level-1 points (session154a.py rcw)'); say()
    S1 = s1.setup(1); S2 = s1.setup(2); M1 = s3.mulmats(S1); M = gcoords(S2)
    Msub = M.extract([k for k in range(9) if k % 3], list(range(6)))
    say('For each window point of the S151 box with N_1(sigma) = +-1: z = z_0 + z_3 c_3 + z_6 c_6 (level-1 c-basis), g = g_0 + g_1 omega')
    say('(exact), sigma, w = delta/sigma, whether w is in A_1 with the members of the row, and w = d phi_eps(beta) (CE1).')
    say('For sigma = 1 also beta in Z[zeta_9] (coefficients in [-2, 2]) and d in K_1 with z = d N(beta), g = d eps beta^2, when found.')
    say()
    say('Index of O_1 theta + O_1 tau(theta) in the relative-trace-zero part of O_2 (|det| of the 6 x 6 coordinate matrix): %s.' % abs(Msub.det()))
    say()
    say('| members | Z (c-basis) | z | g_0 | g_1 | sigma | w = delta/sigma | w in A_1, same members | w = d phi_eps(beta) | RCR1 (d; beta; eps) |')
    say('|---|---|---|---|---|---|---|---|---|---|')
    betas = [b for b in itertools.product(range(-2, 3), repeat=6) if any(b)]
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            A, B, z = a[0], a[1], a[2:]
            ps, qs, zs, gs = pq_of(z)
            p = to_O1(ps); q = to_O1(qs); zz = [z[0], z[3], z[6]]
            zsq = kmul(S1, zz, zz); zcu = kmul(S1, zsq, zz)
            sigma = add([1, 0, 0], scal(3, zsq), p); delta = add(zcu, scal(3, zz), kmul(S1, p, zz), q)
            Ns = s1.norm(S1, s1.poly_of(S1, sigma))
            if abs(Ns) != 1:
                continue
            w = [int(u) for u in kdiv(S1, delta, sigma)]
            Wp = s1.poly_of(S1, w)
            same = s3.E_exact(M1, w) == 0 and (s1.norm(S1, 1 - Wp), s1.norm(S1, 1 + Wp)) == (A, B)
            rep = s3.eis_rep(w) if any(w) and s3.E_exact(M1, w) == 0 else None
            repstr = ('%d phi_%s(%s), N(beta) = %d' % (rep[0], rep[1], s3.estr(rep[2]), s3.enorm(rep[2]))) if rep else '-'
            sol = Msub.solve(sp.Matrix([z[k] for k in range(9) if k % 3]))
            g0 = [sp.nsimplify(u) for u in sol[0:3]]; g1 = [sp.nsimplify(u) for u in sol[3:6]]
            rc = '-'
            if sigma == [1, 0, 0]:
                rc = 'none in box'; hits = []
                for b in betas:
                    ok = True; dvals = []; epsk = None
                    for i, (k1, js) in enumerate(CLASSES):
                        eta = cmath.exp(2j * math.pi * ETA_K[k1] / 9)
                        beta = sum(b[t] * eta ** t for t in range(6)); Nb = abs(beta) ** 2
                        dv = zs[i] / Nb
                        r = gs[i] / (dv * beta ** 2)
                        cands = [e for e in range(6) if abs(r - (1 if e < 3 else -1) * W ** (e % 3)) < 1e-7]
                        if not cands or (epsk is not None and cands[0] != epsk):
                            ok = False; break
                        epsk = cands[0]; dvals.append(dv)
                    if ok:
                        d = np.linalg.solve(E1rows(), np.array(dvals))
                        hits.append((max(abs(t - round(t)) for t in d) > 1e-6, sum(abs(t) for t in b), list(b), [round(t, 6) for t in d], epsk))
                if hits:
                    hits.sort(key=lambda h: (h[0], h[1]))
                    h = hits[0]; nint = sum(1 for t in hits if not t[0])
                    rc = 'd = %s; beta = %s; eps = %s%s (%d solutions in box, %d with d integral)' % (
                        [int(round(t)) if not h[0] else t for t in h[3]], h[2], '+' if h[4] < 3 else '-', 'w^%d' % (h[4] % 3), len(hits), nint)
            say('| %d, %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (A, B, z, zz, g0, g1, sigma, w, same, repstr, rc))
    save('rcw')


if __name__ == '__main__':
    {'gate': gate, 'rand': rand, 'unit': unit, 'map': mapmode, 'rcw': rcwmode}[sys.argv[1]]()
