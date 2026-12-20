"""Session 166 part 2: the goal test. The window points of A_v estimated against the lattice O_v, v = 1..5.

Run: uv run --no-project --with sympy --with mpmath --with python-flint python session166b.py
Output: session166b_out.txt (paths relative to this script).

Pieces (section 3 of session166.md):
- m(s, t) = Integral |1 - x|^-s |1 + x|^-t dx (beta functions); the Rankin bound V_v <= X^(s+t) m^n;
- j_v(a) = rho(a, 2 - a) by the saddle point of the inverse Laplace transform of m^n;
- at v = 1, j_1 and J_1 exactly from the cone;
- the local factors at 2 and 3 by enumeration or sampling (exact norms mod 16 * 3^(v+2));
- the gear factors at 5 <= l < F_v from the residue degree.
"""
import os, sys, random, math
import mpmath as mp
import sympy as sp
from flint import fmpz_mat

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
mp.mp.dps = 30


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def F(v):
    return 6 * 3 ** v - 1


def window_twins(v):
    N = 2 * 3 ** (v + 1); X = F(v) ** 2; out = []
    c = N
    while c + 1 <= X:
        if sp.isprime(c - 1) and sp.isprime(c + 1):
            out.append(c - 1)
        c += N
    return out


def lncovol(v):
    n = 3 ** v
    return mp.mpf(n * (2 * v + 1) - 1) / 4 * mp.log(3)


# ---------------- the one-dimensional integrals
def parts(s, t):
    k = mp.power(2, 1 - s - t)
    Im = k * mp.beta(1 - s, 1 - t)
    IR = k * mp.beta(1 - s, s + t - 1)
    IL = k * mp.beta(1 - t, s + t - 1)
    return Im, IR, IL


def lnm(s, t):
    Im, IR, IL = parts(s, t)
    return mp.log(Im + IR + IL)


def grad(s, t):
    return mp.diff(lambda a: lnm(a, t), s), mp.diff(lambda b: lnm(s, b), t)


def hess(s, t):
    hss = mp.diff(lambda a: lnm(a, t), s, 2)
    htt = mp.diff(lambda b: lnm(s, b), t, 2)
    hst = mp.diff(lambda a: mp.diff(lambda b: lnm(a, b), t), s)
    return hss, hst, htt


def saddle(n, lam, mu, guess):
    f = lambda s, t: [n * grad(s, t)[0] + lam, n * grad(s, t)[1] + mu]
    s, t = mp.findroot(f, guess)
    return s, t


def ln_j(n, A, guess):
    """ln rho_(-,+)(-A, A + 2): saddle point, quadrant factor from the signed transforms at the saddle."""
    lam, mu = mp.log(A), mp.log(A + 2)
    s, t = saddle(n, lam, mu, guess)
    hss, hst, htt = hess(s, t)
    det = hss * htt - hst ** 2
    Im, IR, IL = parts(s, t)
    m00 = Im + IR + IL
    r10 = ((Im - IR + IL) / m00) ** n; r01 = ((Im + IR - IL) / m00) ** n; r11 = ((Im - IR - IL) / m00) ** n
    q = (1 - r10 + r01 - r11) / 4
    lng = n * mp.log(m00) + s * lam + t * mu - mp.log(2 * mp.pi * n * mp.sqrt(det))
    return lng + mp.log(q) - lam - mu, (s, t), q


def rankin(v):
    n = 3 ** v; L = mp.log(F(v) ** 2)
    g = lambda s: 2 * s * L + n * lnm(s, s)
    s0 = mp.findroot(lambda s: mp.diff(g, s), 0.72)
    return g(s0), s0


# ---------------- level 1 exactly on the cone
def j1_exact(c):
    """rho(1 + c, 1 - c) at level 1: (sqrt3/2) Int_0^inf dz [2/sqrt(b^2 - (a - c)^2) + 2/sqrt(b^2 - (a + c)^2)]."""
    tot = mp.mpf(0)
    for cc in (c, -c):
        def f(z, cc=cc):
            w = (3 * z + cc) * (4 * z ** 3 - 3 * z - cc)     # = (2z^3)^2 - (2z^3 - 3z - cc)^2
            return 2 / mp.sqrt(w) if w > 0 else mp.mpf(0)
        # support: 2z^3 > |2z^3 - 3z - cc|  <=>  3z + cc > 0 and 4z^3 - 3z - cc > 0
        lo = max(mp.mpf(0), -mp.mpf(cc) / 3)
        rts = [r for r in mp.polyroots([4, 0, -3, -cc], maxsteps=200, extraprec=50) if abs(mp.im(r)) < 1e-20]
        rts = [mp.re(r) for r in rts]
        lo = max([lo] + rts) if rts else lo
        tot += mp.quad(f, [lo, lo + 1, lo + 10, mp.inf])
    return mp.sqrt(3) / 2 * tot


def J1_exact(C):
    def meas(z):
        al = 2 * z ** 3 - 3 * z; be = 2 * z ** 3
        lo = max(mp.mpf(-1), (al - C) / be); hi = min(mp.mpf(1), (al + C) / be)
        if lo >= hi:
            return mp.mpf(0)
        return 2 * (mp.acos(lo) - mp.acos(hi))
    pts = [mp.mpf(x) for x in (1e-9, 1, 2, 3, 4, 5, 6, 8, 12, 20, 50, 200, 1000)]
    val = mp.quad(meas, pts)
    tail = mp.quad(meas, [1000, mp.inf])
    return mp.sqrt(3) * (val + tail)


# ---------------- local factors at 2 and 3: exact norms mod M of random Z in O_v
def minpoly(v):
    P = [0, 1]   # coefficients low -> high, x
    for _ in range(v):
        # P -> P^3 - 3P
        def mul(a, b):
            r = [0] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                if x:
                    for j, y in enumerate(b):
                        r[i + j] += x * y
            return r
        P3 = mul(mul(P, P), P)
        P = [P3[i] - 3 * (P[i] if i < len(P) else 0) for i in range(len(P3))]
    P[0] += 1
    return P


def normmod(Z, P, n, M):
    cols = []
    r = [x % M for x in Z]
    for j in range(n):
        cols.append(r)
        top = r[n - 1]
        r = [0] + r[:n - 1]
        if top:
            r = [(r[k] - top * P[k]) % M for k in range(n)]
    mat = fmpz_mat(n, n, [cols[j][i] for i in range(n) for j in range(n)])
    return int(mat.det()) % M


def local_factors(v, samples, rng):
    n = 3 ** v
    P = minpoly(v)
    K3 = v + 2; K2 = 4
    M3 = 3 ** K3; M2 = 2 ** K2; M = M3 * M2
    data = []
    for _ in range(samples):
        Z = [rng.randrange(M) for _ in range(n)]
        omZ = [(-x) % M for x in Z]; omZ[0] = (omZ[0] + 1) % M
        opZ = [x % M for x in Z]; opZ[0] = (opZ[0] + 1) % M
        a = normmod(omZ, P, n, M); b = normmod(opZ, P, n, M)
        data.append((a, b))
    res = {}
    for K in range(1, K3 + 1):
        q = 3 ** K
        h1 = sum(1 for a, b in data if (a + b - 2) % q == 0)
        h2 = sum(1 for a, b in data if (a - 1) % q == 0 and (b - 1) % q == 0)
        res[('3', K)] = (h1, q * h1 / samples, h2, q * q * h2 / samples)
    for K in range(1, K2 + 1):
        q = 2 ** K
        h1 = sum(1 for a, b in data if (a + b - 2) % q == 0)
        res[('2', K)] = (h1, q * h1 / samples, None, None)
    h2 = sum(1 for a, b in data if a % 2 == 1 and b % 2 == 1)
    res[('2tw', 1)] = (h2, 4 * h2 / samples)
    return res


def pick(res, key, K_max, idx_h, idx_val, minhits=30):
    best = None
    for K in range(1, K_max + 1):
        r = res[(key, K)]
        if r[idx_h] is not None and r[idx_h] >= minhits:
            best = (K, r[idx_val])
    return best


def resdeg(l, v):
    m = 3 ** (v + 1)
    x = l % m; k = 1
    while x != 1 and x != m - 1:
        x = (x * l) % m; k += 1
    return k


def gear_factor(v):
    n = 3 ** v
    g = mp.mpf(1)
    for l in sp.primerange(5, F(v)):
        f = resdeg(l, v)
        g *= (mp.mpf(l) / (l - 1)) ** 2 * (1 - 2 * mp.power(l, -f)) ** (mp.mpf(n) / f)
    return g


def line_factor():
    g = mp.mpf(1)
    for l in sp.primerange(5, 10 ** 6):
        g *= 1 - mp.mpf(1) / (l - 1) ** 2
    return g


def main():
    rng = random.Random(166)
    say('Session 166 part 2: the goal test, v = 1..5')
    say()
    say('== 1. m(s, s) and its minimum (the per-embedding size of the region)')
    s0 = mp.findroot(lambda s: mp.diff(lambda u: lnm(u, u), s), 0.72)
    say('argmin_s m(s, s) = %s   m = %s   ln m = %s' % (mp.nstr(s0, 8), mp.nstr(mp.exp(lnm(s0, s0)), 8),
                                                      mp.nstr(lnm(s0, s0), 8)))
    say('crossover: ln m_min against (2v+1) ln3 / 4: v* = (4 ln m_min / ln 3 - 1)/2 = %s'
        % mp.nstr((4 * lnm(s0, s0) / mp.log(3) - 1) / 2, 8))
    for v in range(1, 9):
        say('  v=%d  (2v+1) ln3/4 = %s' % (v, mp.nstr((2 * v + 1) * mp.log(3) / 4, 6)))
    say()
    say('== 2. Rankin: ln V_v <= min_s [2 s ln X_v + n ln m(s, s)]; against ln covol_v (PROVED inequality)')
    say('| v | n | X_v | s* | ln V bound | ln covol | ln U_v = ln(V bound / covol) | U_v |')
    say('|---|---|---|---|---|---|---|---|')
    U = {}
    for v in range(1, 9):
        n = 3 ** v
        lv, s = rankin(v)
        lc = lncovol(v)
        U[v] = lv - lc
        say('| %d | %d | %d | %s | %s | %s | %s | %s |' % (v, n, F(v) ** 2, mp.nstr(s, 6), mp.nstr(lv, 8), mp.nstr(lc, 8),
                                                         mp.nstr(lv - lc, 8), mp.nstr(mp.exp(lv - lc), 4)))
    tail = sum(mp.exp(U[v]) for v in range(5, 9))
    say('sum of U_v over v = 5..8: %s' % mp.nstr(tail, 4))
    say('fixed-s bound for every v (s = s0): ln U_v <= 3^v (ln m(s0) - (2v+1) ln3/4) + 2 s0 ln X_v + ln3/4:')
    for v in range(5, 9):
        n = 3 ** v
        b = n * (lnm(s0, s0) - (2 * v + 1) * mp.log(3) / 4) + 2 * s0 * mp.log(F(v) ** 2) + mp.log(3) / 4
        say('  v=%d  bound %s' % (v, mp.nstr(b, 8)))
    say()
    say('== 3. level 1 exactly on the cone (window |c| <= 288)')
    J1 = J1_exact(mp.mpf(288))
    say('J_1 = %s' % mp.nstr(J1, 10))
    tw1 = window_twins(1)
    j1 = {}
    for p in tw1:
        j1[p] = j1_exact(p + 1)
        say('  j_1 at c = p + 1 = %d: %s' % (p + 1, mp.nstr(j1[p], 8)))
    say()
    say('== 4. the saddle point for j_v at the window twins; J_v by integration over ln|a|')
    LJ = {}; jtw = {}
    for v in range(1, 6):
        n = 3 ** v
        X = F(v) ** 2
        guess = [s0, s0]
        us = [mp.mpf(k) / 40 * mp.log(X - 2) for k in range(0, 41)]
        vals = []
        for u in us:
            A = mp.e ** u
            lj, st, q = ln_j(n, A, guess)
            guess = [st[0], st[1]]
            vals.append(2 * mp.exp(lj) * A)        # both orientations, dA = A du
        h = us[1] - us[0]
        J = h * (sum(vals) - (vals[0] + vals[-1]) / 2)
        LJ[v] = mp.log(J)
        say('v=%d  J_v (saddle, trapezoid on 41 points of ln|a| in [0, ln X]) = %s   ln J_v = %s'
            % (v, mp.nstr(J, 6), mp.nstr(LJ[v], 8)))
        jtw[v] = {}
        g2 = [s0, s0]
        for p in window_twins(v):
            lj, st, q = ln_j(n, mp.mpf(p), g2)
            g2 = [st[0], st[1]]
            jtw[v][p] = lj
        ps = sorted(jtw[v])
        say('   saddle at the smallest twin p=%d: (s,t)=(%s, %s), quadrant factor %s, ln j = %s'
            % (ps[0], mp.nstr(st[0], 6), mp.nstr(st[1], 6), mp.nstr(q, 6), mp.nstr(jtw[v][ps[0]], 8)))
        if v == 1:
            say('   level-1 check, saddle against exact: J_1 %s vs %s; j_1 at the six twins:' % (mp.nstr(J, 6), mp.nstr(J1, 6)))
            for p in ps:
                say('     p=%d  saddle %s  exact %s' % (p, mp.nstr(mp.exp(jtw[v][p]), 6), mp.nstr(j1[p], 6)))
    say()
    say('== 5. local factors at 2 and 3 (exact norms mod 16 * 3^(v+2))')
    LF = {}
    for v, smp in ((1, 20000), (2, 20000), (3, 5000), (4, 2000), (5, 500)):
        res = local_factors(v, smp, rng)
        say('v=%d  samples %d' % (v, smp))
        for K in range(1, v + 3):
            h1, c1, h2, c2 = res[('3', K)]
            say('   3^%d: P(a+b=2) hits %d -> c_3 = %s;  P(a=b=1) hits %d -> c_3tw = %s' % (K, h1, mp.nstr(c1, 5), h2, mp.nstr(c2, 5)))
        for K in range(1, 5):
            h1, c1, _, _ = res[('2', K)]
            say('   2^%d: P(a+b=2) hits %d -> c_2 = %s' % (K, h1, mp.nstr(c1, 5)))
        h, c = res[('2tw', 1)]
        say('   2: P(a, b odd) hits %d -> c_2tw = %s' % (h, mp.nstr(c, 5)))
        c3 = pick(res, '3', v + 2, 0, 1); c3t = pick(res, '3', v + 1, 2, 3); c2 = pick(res, '2', 4, 0, 1)
        LF[v] = dict(c3=c3[1], c3t=c3t[1], c2=c2[1], c2t=c)
        say('   chosen (largest K with >= 30 hits): c_3 = %s (K=%d), c_3tw = %s (K=%d), c_2 = %s (K=%d), c_2tw = %s'
            % (mp.nstr(c3[1], 5), c3[0], mp.nstr(c3t[1], 5), c3t[0], mp.nstr(c2[1], 5), c2[0], mp.nstr(c, 5)))
    say()
    say('== 6. the estimates')
    lf = line_factor()
    say('line factor prod_(5 <= l < 10^6) (1 - 1/(l-1)^2) = %s' % mp.nstr(lf, 8))
    say('| v | n | F_v^2 | window twins | ln V bound - ln covol | ln J_v | ln covol | E_v (all window points / (Gal x mirror)) | gear factor G_v | e_v (per window twin, mean) | e_v min | e_v max |')
    say('|---|---|---|---|---|---|---|---|---|---|---|---|')
    EV = {}; ev = {}
    for v in range(1, 6):
        n = 3 ** v; lc = lncovol(v)
        L = LF[v]
        S = L['c2'] * L['c3'] * lf
        if v == 1:
            Jv = J1
        else:
            Jv = mp.exp(LJ[v])
        E = S * Jv / (2 * n * mp.exp(lc))
        G = gear_factor(v)
        Stw = L['c2t'] * L['c3t'] * n * n * G
        es = []
        for p, lj in sorted(jtw[v].items()):
            jj = j1[p] if v == 1 else mp.exp(lj)
            es.append(2 * Stw * jj / (2 * n * mp.exp(lc)))
        EV[v] = E; ev[v] = sum(es) / len(es)
        say('| %d | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            v, n, F(v) ** 2, len(es), mp.nstr(U[v], 6), mp.nstr(mp.log(Jv), 6), mp.nstr(lc, 6), mp.nstr(E, 4),
            mp.nstr(G, 5), mp.nstr(ev[v], 4), mp.nstr(min(es), 4), mp.nstr(max(es), 4)))
    say()
    say('level-1 gate inputs: E_1 = %s, e_1 mean = %s' % (mp.nstr(EV[1], 6), mp.nstr(ev[1], 6)))
    say('per-twin at level 1 (exact j_1):')
    n = 3; lc = lncovol(1); L = LF[1]; G = gear_factor(1)
    for p in sorted(j1):
        e = 2 * L['c2t'] * L['c3t'] * n * n * G * j1[p] / (2 * n * mp.exp(lc))
        say('  (%d, %d): e_1 = %s' % (p, p + 2, mp.nstr(e, 5)))
    with open(os.path.join(HERE, 'session166b_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
