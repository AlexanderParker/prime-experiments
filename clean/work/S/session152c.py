# Session 152: the level map LM. For X in O_1 (inside O_2): N_2(X -+ theta_2) = N_1(T(X) -+ theta_1).
# Checks: (1) the identity at random X in O_1; (2) which level-2 window points X lie in O_1;
# (3) which level-1 window points Y of A_1 are T(X) for X in O_1.
import os, sys, itertools
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1

x = sp.symbols('x')
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def main():
    S1 = s1.setup(1); S2 = s1.setup(2)
    th2 = sp.Poly(x, x)
    say('# Session 152: the level map LM (session152c.py)'); say()
    # theta_1 inside K_2: theta_1 = T(theta_2) = c_3 at level 2
    t1in2 = (th2 ** 3 - 3 * th2).rem(S2['m'])
    say('- theta_1 = T(theta_2) in the c-basis of K_2: %s' % s1.ccoords(S2, t1in2))
    rng = np.random.default_rng(152)
    bad = 0
    for _ in range(10):
        a, b, c = [int(u) for u in rng.integers(-9, 10, size=3)]
        X1 = sp.Poly(a + b * x + c * x ** 2, x)           # in O_1, power basis of theta_1
        X2 = sp.Poly(a + b * t1in2.as_expr() + c * t1in2.as_expr() ** 2, x).rem(S2['m'])
        TX = (X1 ** 3 - 3 * X1).rem(S1['m'])
        l = (s1.norm(S2, X2 - th2), s1.norm(S2, X2 + th2))
        r = (s1.norm(S1, TX - sp.Poly(x, x)), s1.norm(S1, TX + sp.Poly(x, x)))
        bad += (l != r)
    say('- N_2(X -+ theta_2) = N_1(T(X) -+ theta_1) at 10 random X in O_1 (coordinates in [-9, 9]): failures %d' % bad)
    # (2) level-2 window points in O_1: X = theta_2 Z; c-coordinates of X supported on {0, 3, 6}
    n_in = 0; tot = 0; hits = []
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            z = a[2:]
            Xc = s1.ccoords(S2, (th2 * s1.poly_of(S2, z)).rem(S2['m']))
            tot += 1
            if all(Xc[k] == 0 for k in range(9) if k not in (0, 3, 6)):
                n_in += 1; hits.append((a[0], a[1], Xc))
    say('- level-2 window points (S151 box, %d) with X in O_1 (c-coordinates of X only at 0, 3, 6): %d %s' % (tot, n_in, hits[:5]))
    # (3) level-1 A_1 points Y (power basis of theta_1) that are T(X), X in O_1
    say(); say('| Y on A_1 (X-coordinates, power basis) | members | X in O_1 with T(X) = Y |'); say('|---|---|---|')
    E = S1['E']; th = S1['th']
    # power basis -> embeddings
    Pw = np.array([[t ** i for i in range(3)] for t in th])
    Ys = [(3, 0, 0), (3, 0, -3), (4, 0, -4), (6, 0, 0), (12, -40, 20), (2, 0, -2)]
    # add the level-1 points of 45, 135, 333 from session152b (Z c-basis) converted to X power basis
    for zc in ([-35, 25, -15], [-19, -21, -16], [-63, 27, 72]):
        Xp = s1.pcoords(S1, (sp.Poly(x, x) * s1.poly_of(S1, zc)).rem(S1['m']))
        Ys.append(tuple(Xp))
    for Y in Ys:
        Yp = sp.Poly(Y[0] + Y[1] * x + Y[2] * x ** 2, x)
        mem = (s1.norm(S1, Yp - sp.Poly(x, x)), s1.norm(S1, Yp + sp.Poly(x, x)))
        Ye = Pw @ np.array(Y, dtype=float)
        roots = [np.roots([1, 0, -3, -yj]) for yj in Ye]
        sols = []
        for combo in itertools.product(*roots):
            if any(abs(np.imag(cv)) > 1e-9 for cv in combo):
                continue
            v = np.linalg.solve(Pw, np.real(np.array(combo)))
            if np.all(np.abs(v - np.rint(v)) < 1e-6):
                sols.append([int(u) for u in np.rint(v)])
        say('| %s | %s | %s |' % (Y, mem, sols or 'none'))
    with open(os.path.join(HERE, 'session152c_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
