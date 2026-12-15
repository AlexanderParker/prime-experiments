# Session 156, line S: lifts of A_(V-1) window points to A_V along UCN (V = 2 gate, V = 3 test), and LXP at v = 3.
# Lift equation (session156.md 1.1): for a unit sigma of norm 1 and z in O_(V-1),
#   n3 = 3 z^2 - sigma + 1,  q = sigma w - z^3 - 3 z + n3 z,  T = 4 n3^3 - 27 q^2 = Yt^2 (Yt = 9Y in O_(V-1)),
#   rho = (q + (Yt/9) sqrt(-3))/2 with rho/eta a cube in Q(zeta_(3^V)); then g = (rho/eta)^(1/3), Z = z + g xi + conj.
# Modes: gate (pre-check, LXP, the v = 2 lift gate), lift (the four level-3 columns).
import os, sys, math, cmath, itertools
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1
import session153a as s3

x, X = sp.symbols('x X')
OUT = []
P1 = [109, 163, 271]
P2 = [109, 163, 271, 379, 433]


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def save(name):
    with open(os.path.join(HERE, 'session156a_%s.txt' % name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


class Base:
    """K_B with its c-basis (zeta of order Qb = 3^(B+1)), exact multiplication, real and mod-p embeddings."""

    def __init__(self, B):
        S = s1.setup(B)
        self.S = S; self.B = B; self.n = S['n']; self.Qb = S['Q']; self.js = S['js']
        self.Ms = s3.mulmats(S); self.E = S['E']; self.Einv = np.linalg.inv(self.E)
        self.units = [j for j in range(1, self.Qb) if j % 3]
        self.modp = {}
        for p in sorted(set(P1 + P2)):
            assert (p - 1) % self.Qb == 0
            g = sp.primitive_root(p); r0 = pow(g, (p - 1) // self.Qb, p)
            Ep = np.array([[1] + [(pow(r0, j * k, p) + pow(r0, (-j * k) % (p - 1), p)) % p for k in range(1, self.n)]
                           for j in self.js], dtype=np.int64)
            qr = np.zeros(p, dtype=bool); qr[0] = True
            for t in range(1, p):
                qr[t * t % p] = True
            self.modp[p] = (r0, Ep, qr)

    def mat(self, a):
        n = self.n
        return [[sum(a[k] * self.Ms[k][r][c] for k in range(n) if a[k]) for c in range(n)] for r in range(n)]

    def mul(self, a, b):
        M = self.mat(a)
        return [sum(M[r][c] * b[c] for c in range(self.n)) for r in range(self.n)]

    def norm(self, a):
        return s3.det_int(self.mat(a))

    def add(self, *vs):
        return [sum(t) for t in zip(*vs)]

    def sc(self, k, a):
        return [k * t for t in a]

    def one(self):
        return [1] + [0] * (self.n - 1)

    def from_emb(self, vals, den=1):
        a = self.Einv @ np.array(vals)
        r = [int(round(t * den)) for t in a]
        if max(abs(t * den - s) for t, s in zip(a, r)) > 1e-6 * (1 + max(abs(t) for t in a)):
            return None
        return r

    def idx(self, j):
        j %= self.Qb
        return self.js.index(j if j <= self.Qb // 2 else self.Qb - j)


# ------------------------------------------------------------------ the lift equation

def invariants(K, sigma, w, z):
    z2 = K.mul(z, z); z3 = K.mul(z2, z)
    n3 = K.add(K.sc(3, z2), K.sc(-1, sigma), K.one())
    q = K.add(K.mul(sigma, w), K.sc(-1, z3), K.sc(-3, z), K.mul(n3, z))
    T = K.add(K.sc(4, K.mul(n3, K.mul(n3, n3))), K.sc(-27, K.mul(q, q)))
    return n3, q, T


def filt(K, sigma, w, Zb):
    """indices of the z (rows of Zb) passing reality and the mod-p square test of T"""
    E = K.E
    zf = Zb @ E.T; sf = E @ np.array(sigma, dtype=float); wf = E @ np.array(w, dtype=float)
    n3 = 3 * zf * zf - sf + 1
    q = sf * wf - zf ** 3 - 3 * zf + n3 * zf
    T = 4 * n3 ** 3 - 27 * q * q
    scale = 1 + np.abs(4 * n3 ** 3) + 27 * q * q
    ok = np.all(T >= -1e-9 * scale, axis=1) & np.any(np.abs(T) > 1e-9 * scale, axis=1)
    cnt = [len(Zb), int(ok.sum())]
    for p in P1:
        if not ok.any():
            cnt.append(0); continue
        r0, Ep, qr = K.modp[p]
        zp = (Zb[ok].astype(np.int64) @ Ep.T) % p
        spv = (Ep @ (np.array(sigma, dtype=object) % p)).astype(np.int64) % p
        wpv = (Ep @ (np.array(w, dtype=object) % p)).astype(np.int64) % p
        n3p = (3 * zp * zp - spv + 1) % p
        qp = (spv * wpv - zp * zp % p * zp - 3 * zp + n3p * zp) % p
        Tp = (4 * (n3p * n3p % p) * n3p - 27 * qp * qp) % p
        good = np.all(qr[Tp], axis=1)
        sub = np.where(ok)[0]
        ok = np.zeros(len(Zb), dtype=bool); ok[sub[good]] = True
        cnt.append(int(ok.sum()))
    return np.where(ok)[0], cnt


def exact_sqrt(K, T):
    vals = K.E @ np.array(T, dtype=float)
    if np.any(vals < -1e-6 * (1 + np.abs(vals))):
        return None
    rt = np.sqrt(np.maximum(vals, 0))
    for signs in itertools.product((1, -1), repeat=K.n - 1):
        cand = K.from_emb(rt * np.array((1,) + signs))
        if cand is not None and K.mul(cand, cand) == list(T):
            return cand
    return None


def cube_test(K, q, Yt):
    for p in P2:
        r0, Ep, qr = K.modp[p]
        qv = (Ep @ (np.array(q, dtype=object) % p)) % p
        yv = (Ep @ (np.array(Yt, dtype=object) % p)) % p
        i2, i9 = pow(2, p - 2, p), pow(9, p - 2, p)
        for j in K.units:
            zeta = pow(r0, j, p); om = pow(zeta, K.Qb // 3, p); s3m = (om - om * om) % p
            k = K.idx(j)
            rho = (int(qv[k]) + int(yv[k]) * i9 * s3m) * i2 % p
            t = rho * pow(zeta, p - 2, p) % p
            if t and pow(t, (p - 1) // 3, p) != 1:
                return False
    return True


def cheb(k):
    a, b = sp.Integer(2), x
    if k == 0:
        return sp.Integer(1)
    for _ in range(k - 1):
        a, b = b, sp.expand(x * b - a)
    return b


def top_field(V):
    p = x
    for _ in range(V):
        p = sp.expand(p ** 3 - 3 * p)
    m = sp.Poly(p + 1, x); N = 3 ** V; Q = 3 ** (V + 1)
    Js = [J for J in range(1, Q // 2 + 1) if J % 3]
    EV = np.array([[1.0] + [2 * math.cos(2 * math.pi * k * J / Q) for k in range(1, N)] for J in Js])
    C = [cheb(k) for k in range(N)]
    return dict(m=m, N=N, Q=Q, Js=Js, EV=EV, EVinv=np.linalg.inv(EV), C=C)


def exact_norm(TF, coords):
    f = sp.Poly(sum(int(c) * TF['C'][k] for k, c in enumerate(coords) if c), x)
    return int(sp.resultant(TF['m'].as_expr(), f.as_expr(), x))


def build(K, TF, z, q, Yt, sign):
    """all Z in O_V from the cube roots g of rho/eta; returns list of Z c-coordinates"""
    Qb = K.Qb; nb = K.n; deg = 2 * nb
    zf = K.E @ np.array(z, dtype=float); qf = K.E @ np.array(q, dtype=float); yf = K.E @ np.array(Yt, dtype=float) / 9
    reps = K.js  # g at zeta -> e^(2 pi i j / Qb), j in reps; at -j the conjugate
    allj = reps + [Qb - j for j in reps]
    V = np.array([[cmath.exp(2j * math.pi * jj * c / Qb) for c in range(deg)] for jj in allj])
    Vinv = np.linalg.inv(V)
    base = []
    for i, j in enumerate(reps):
        om = cmath.exp(2j * math.pi * j / 3)
        rho = (qf[i] + sign * yf[i] * (om - om * om)) / 2
        t = rho / cmath.exp(2j * math.pi * j / Qb)
        base.append(abs(t) ** (1 / 3) * cmath.exp(1j * cmath.phase(t) / 3))
    W3 = [1, cmath.exp(2j * math.pi / 3), cmath.exp(-2j * math.pi / 3)]
    out = []
    for ch in itertools.product(range(3), repeat=nb):
        gv = [base[i] * W3[ch[i]] for i in range(nb)]
        gfull = np.array(gv + [c.conjugate() for c in gv])
        co = Vinv @ gfull
        if np.max(np.abs(co.imag)) > 1e-6 or np.max(np.abs(3 * co.real - np.round(3 * co.real))) > 1e-6:
            continue
        gc = co.real
        # Z at the top embeddings
        Zv = []
        for J in TF['Js']:
            gJ = sum(gc[c] * cmath.exp(2j * math.pi * c * J / Qb) for c in range(deg))
            xi = cmath.exp(2j * math.pi * J / TF['Q'])
            zJ = z[0] + sum(z[k] * 2 * math.cos(2 * math.pi * k * J / Qb) for k in range(1, nb))
            Zv.append(zJ + 2 * (gJ * xi).real)
        Zc = TF['EVinv'] @ np.array(Zv)
        Zr = [int(round(t)) for t in Zc]
        if max(abs(t - s) for t, s in zip(Zc, Zr)) < 1e-6:
            out.append((Zr, [round(3 * t) for t in gc]))
    return out


def lift_search(K, TF, sigma, w, Zb, members, tag):
    idx, cnt = filt(K, sigma, w, Zb)
    found = []; nsq = 0; ncube = 0
    for i in idx:
        z = [int(t) for t in Zb[i]]
        n3, q, T = invariants(K, sigma, w, z)
        Yt = exact_sqrt(K, T)
        if Yt is None:
            continue
        nsq += 1
        for sign in (1, -1):
            if not cube_test(K, q, K.sc(sign, Yt)):
                continue
            ncube += 1
            for Zr, g3 in build(K, TF, z, q, Yt, sign):
                Nm = exact_norm(TF, [1 - Zr[0]] + [-t for t in Zr[1:]])
                Np = exact_norm(TF, [1 + Zr[0]] + Zr[1:])
                found.append((z, sign, Zr, g3, Nm, Np, (Nm, Np) == members))
    return cnt + [nsq, ncube], found


def zbox(n, R):
    return np.array(list(itertools.product(range(-R, R + 1), repeat=n)), dtype=float)


# ------------------------------------------------------------------ modes

def gate():
    say('# Session 156: gates (session156a.py gate)'); say()
    K2 = Base(2)
    # the manager's pre-check: lambda_3 X^3 - 3X + w has no root in K_2
    rows = load_rows()
    say('## The pre-check (sigma = 1, beta = 1, A = lambda_3 = 2 - theta_2): resultant of lambda_3 X^3 - 3X + w with the minimal polynomial of theta_2')
    say('| column | row (A, B, w) | factor degrees of the resultant (over Q) |'); say('|---|---|---|')
    m2 = K2.S['m'].as_expr()
    for col in (135, 270, 378, 432):
        A, B, w = rows[col][0]
        wx = sum(w[k] * K2.S['basis'][k].as_expr() for k in range(9) if w[k])
        R = sp.Poly(sp.resultant(m2, (2 - x) * X ** 3 - 3 * X + wx, x), X)
        fl = sp.factor_list(R)
        say('| %d | %d, %d, %s | %s |' % (col, A, B, w, sorted(sp.degree(f, X) for f, e in fl[1] for _ in range(e))))
    say()
    # LXP at v = 3
    say('## LXP at v = 3: u = theta_2 - 1, lambda_3 = 2 - theta_2, delta = 3u - lambda_3 u^3 (exact in O_2)')
    one = K2.one(); u = [-1, 1] + [0] * 7; lam = [2, -1] + [0] * 7
    F3 = lambda d: K2.add(K2.sc(3, d), K2.sc(-1, K2.mul(lam, K2.mul(d, K2.mul(d, d)))))
    dl = F3(u)
    Nm = K2.norm(K2.add(one, K2.sc(-1, dl))); Np = K2.norm(K2.add(one, dl))
    say('- delta = %s; N_2(1 - delta) = %d = %s; N_2(1 + delta) = %d = %s; D = %d' % (dl, Nm, s1.fac(Nm), Np, s1.fac(Np), Nm + Np))
    # the sine-ratio scan at v = 3 and v = 2
    for lev, K, lamc in ((3, K2, lam), (2, None, None)):
        if lev == 2:
            K = Base(1); lamc = [2, -1, 0]
        Qb = K.Qb; half = [a for a in range(1, Qb // 2 + 1) if a % 3]
        Fv = lambda d: K.add(K.sc(3, d), K.sc(-1, K.mul(lamc, K.mul(d, K.mul(d, d)))))
        hits = []; tot = 0
        for a in half:
            for b in half:
                vals = [math.sin(2 * math.pi * a * j / Qb) / math.sin(2 * math.pi * b * j / Qb) for j in K.js]
                d = K.from_emb(vals)
                for sg in (1, -1):
                    dd = K.sc(sg, d); tot += 1
                    Y = Fv(dd)
                    if s3.E_exact(K.Ms, Y) == 0:
                        nm = K.norm(K.add(K.one(), K.sc(-1, Y))); np_ = K.norm(K.add(K.one(), Y))
                        if (abs(nm), abs(np_)) != (1, 1):
                            hits.append((a, b, sg, dd, Y, nm, np_))
        say('- v = %d: the %d units +-s_a/s_b (a, b in 1..%d prime to 3) under F_%d = 3d - lambda_%d d^3: non-trivial points of A_%d: %d' % (
            lev, tot, Qb // 2, lev, lev, lev - 1, len(hits)))
        for h in hits:
            say('  - +-s_%d/s_%d (sign %d): d = %s, F(d) = %s, members %d, %d' % h)
    # s_13/s_1 at v = 3
    vals = [math.sin(2 * math.pi * 13 * j / 27) / math.sin(2 * math.pi * j / 27) for j in K2.js]
    d13 = K2.from_emb(vals)
    Y = F3(d13)
    say('- v = 3: s_13/s_1 = (zeta^13 - zeta^-13)/(zeta - zeta^-1) = %s (c-basis); F_3 of it in A_2: %s' % (d13, s3.E_exact(K2.Ms, Y) == 0))
    say()
    # the v = 2 lift gate
    say('## The lift equation at v = 2 (base K_1): the S154 lifts reproduced')
    K1 = Base(1); TF2 = top_field(2)
    Zb = zbox(3, 2)
    for name, sigma, w, mem in (('18, sigma = 1', [1, 0, 0], [-28, 20, -12], (-107, 109)),
                                ('45, sigma = (-53, -60, -39)', [-53, -60, -39], [-35, 25, -15], (-269, 271))):
        cnt, found = lift_search(K1, TF2, sigma, w, Zb, mem, name)
        say('- %s, w = %s, z in [-2, 2]^3: filter counts (box, real, mod %s, square, cube) = %s; lifts with the members kept: %d' % (
            name, w, P1, cnt, sum(1 for f in found if f[6])))
        for f in found[:6]:
            say('  - z = %s, sign %d: Z = %s, 3g = %s, members %d, %d, kept %s' % f)
    save('gate')


def load_rows():
    want = {809: 135, 1619: 270, 2267: 378, 2591: 432}
    rows = {c: [] for c in want.values()}
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(t) for t in line.split()]
            lo = min(abs(a[0]), abs(a[1]))
            if lo in want:
                rows[want[lo]].append((a[0], a[1], a[2:]))
    return rows


def unit_box(K):
    us = []
    for a in (2, 4, 5, 7, 8, 10, 11, 13):
        us.append(K.from_emb([math.sin(2 * math.pi * a * j / 27) / math.sin(2 * math.pi * j / 27) for j in K.js]))
    inv = [K.from_emb([math.sin(2 * math.pi * j / 27) / math.sin(2 * math.pi * a * j / 27) for j in K.js])
           for a in (2, 4, 5, 7, 8, 10, 11, 13)]
    box = [('1', K.one())]
    for i in range(8):
        for e in (1, -1):
            box.append(('u%d^%d' % ((2, 4, 5, 7, 8, 10, 11, 13)[i], e), us[i] if e == 1 else inv[i]))
    for i in range(8):
        for k in range(i + 1, 8):
            for e in (1, -1):
                for f in (1, -1):
                    a = us[i] if e == 1 else inv[i]; b = us[k] if f == 1 else inv[k]
                    box.append(('u%d^%d u%d^%d' % ((2, 4, 5, 7, 8, 10, 11, 13)[i], e, (2, 4, 5, 7, 8, 10, 11, 13)[k], f), K.mul(a, b)))
    out = []
    for nm, s in box:
        N = K.norm(s)
        assert abs(N) == 1, (nm, N)
        out.append((nm if N == 1 else '-' + nm, s if N == 1 else K.sc(-1, s)))
    return out


def lift():
    part = sys.argv[2] if len(sys.argv) > 2 else 'all'
    say('# Session 156: lifts of the A_2 rows of 135, 270, 378, 432 to A_3 (session156a.py lift %s)' % part); say()
    K = Base(2); TF = top_field(3); rows = load_rows()
    say('Rows: %s.' % ', '.join('%d: %d' % (c, len(rows[c])) for c in rows))
    say('Filter counts per line: (z tested, real, square mod %s, exact square, cube mod %s); then the lifts.' % (P1, P2)); say()
    tot = {}
    if part in ('all', 's1big'):
        Zb = zbox(9, 2)
        say('## sigma = 1, z in [-2, 2]^9 (1953125 z), first row of each column')
        for col in rows:
            A, B, w = rows[col][0]
            cnt = np.zeros(7, dtype=np.int64); found = []
            for s in range(0, len(Zb), 250000):
                c, f = lift_search(K, TF, K.one(), w, Zb[s:s + 250000], (A, B), col)
                cnt += np.array(c); found += f
            say('- %d, row (%d, %d, %s): %s; lifts %d (members kept %d)' % (col, A, B, w, [int(t) for t in cnt], len(found), sum(1 for f in found if f[6])))
            for f in found[:8]:
                say('  - z = %s, sign %d: Z = %s, 3g = %s, members %d, %d, kept %s' % f)
        say()
    if part in ('all', 'units'):
        Zb = zbox(9, 1)
        ub = unit_box(K)
        say('## sigma in the unit box (%d units of norm 1, sigma = 1 first), z in [-1, 1]^9 (19683 z), every row' % len(ub))
        say('| column | rows | (sigma, row) pairs | z tested | real | square mod 109 | mod 163 | mod 271 | exact square | cube | lifts | members kept |')
        say('|---|---|---|---|---|---|---|---|---|---|---|---|')
        allfound = []
        for col in rows:
            cnt = np.zeros(7, dtype=np.int64); npairs = 0; found = []
            for A, B, w in rows[col]:
                for nm, sg in ub:
                    c, f = lift_search(K, TF, sg, w, Zb, (A, B), col)
                    cnt += np.array(c); npairs += 1
                    found += [(nm, w) + t for t in f]
            say('| %d | %d | %d | %s | %d | %d |' % (col, len(rows[col]), npairs, ' | '.join(str(int(t)) for t in cnt), len(found), sum(1 for f in found if f[8])))
            allfound += [(col,) + f for f in found]
        say()
        for f in allfound[:20]:
            say('- %d, sigma %s, w = %s: z = %s, sign %d, Z = %s, 3g = %s, members %d, %d, kept %s' % f)
        say()
    save('lift_%s' % part)


if __name__ == '__main__':
    {'gate': gate, 'lift': lift}[sys.argv[1]]()
