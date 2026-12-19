"""Session 165 part 3: the unit plane Z = z + t theta_2 (pre-registered UHY, session165.md section 4.2).

1. A_2 on the unit plane: N_1(Phi(1 - z, t)) + N_1(Phi(1 + z, -t)) = 2, Phi(X, T) = X^3 - 3 X T^2 - theta_1 T^3.
2. The Galois conjugates of the columns X / theta_2: which plane, which line.
3. UHY on the points on file in the nine planes g = t zeta_9^k.
4. The one enumeration: z, t in O_1, every coordinate (basis 1, c_1, c_2) in [-5, 5]; every twin point in full.

Run: uv run --no-project --with sympy --with numpy --with mpmath --with python-flint python session165c.py
Output: session165c_out.txt (paths relative to this script).
"""
import os, sys, itertools
from fractions import Fraction
from collections import defaultdict
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A
import session165a as S

R9, R27 = A.R9, A.R27
OUT = []
BOX = 5


def say(s=''):
    OUT.append(s); print(s)


# K_1 in basis 1, c1, c2: c1^2 = 2 + c2, c1 c2 = c1 - 1, c2^2 = 2 - c1 - c2
def m1(a, b):
    a0, a1, a2 = a; b0, b1, b2 = b
    return (a0 * b0 + 2 * a1 * b1 - a1 * b2 - a2 * b1 + 2 * a2 * b2,
            a0 * b1 + a1 * b0 + a1 * b2 + a2 * b1 - a2 * b2,
            a0 * b2 + a2 * b0 + a1 * b1 - a2 * b2)


def g1(a):
    a0, a1, a2 = a
    return (a0, -a2, a1 - a2)


def n1(a):
    p = m1(m1(a, g1(a)), g1(g1(a)))
    return p[0]


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sc(k, a):
    return tuple(k * x for x in a)


TH1 = (0, 1, 0)


def phi(X, T):
    X2 = m1(X, X); T2 = m1(T, T)
    return sub(sub(m1(X2, X), sc(3, m1(X, T2))), m1(TH1, m1(T2, T)))


def image(z, t):
    kap = sub(m1(z, z), m1(t, t))
    sig = add((1, 0, 0), sc(3, kap))
    a = phi(sub((1, 0, 0), z), t); b = phi(add((1, 0, 0), z), sc(-1, t))
    dl = tuple((y - x) // 2 for x, y in zip(a, b))
    return sig, dl, a, b


def Zof(z, t):
    """unit plane: g = t real -> Z = (z0, t0, t1, z1, t1, t2, z2, t2, 0)."""
    return (z[0], t[0], t[1], z[1], t[1], t[2], z[2], t[2], 0)


# numpy versions (int64), arrays of shape (..., 3)
def m1v(a, b):
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]; b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a0 * b0 + 2 * a1 * b1 - a1 * b2 - a2 * b1 + 2 * a2 * b2,
                     a0 * b1 + a1 * b0 + a1 * b2 + a2 * b1 - a2 * b2,
                     a0 * b2 + a2 * b0 + a1 * b1 - a2 * b2], axis=-1)


def g1v(a):
    return np.stack([a[..., 0], -a[..., 2], a[..., 1] - a[..., 2]], axis=-1)


def n1v(a):
    return m1v(m1v(a, g1v(a)), g1v(g1v(a)))[..., 0]


def phiv(X, T):
    X2 = m1v(X, X); T2 = m1v(T, T)
    th = np.zeros_like(T); th[..., 1] = 1
    return m1v(X2, X) - 3 * m1v(X, T2) - m1v(th, m1v(T2, T))


def k27_to_basis(e):
    """real element of Z[zeta_27] -> coordinates in basis 1, c_1 .. c_8 (exact)."""
    M = sp.Matrix([A.k2_elem(tuple(1 if j == i else 0 for j in range(9))) for i in range(9)]).T
    sol = M.solve_least_squares(sp.Matrix(e)) if False else None
    # exact solve on 9 independent rows
    for rows in itertools.combinations(range(18), 9):
        Ms = M.extract(list(rows), list(range(9)))
        if Ms.det() != 0:
            sol = Ms.LUsolve(sp.Matrix([e[r] for r in rows]))
            break
    vec = [sp.nsimplify(x) for x in sol]
    assert sp.Matrix(M * sp.Matrix(vec)) == sp.Matrix(e)
    return tuple(int(x) for x in vec)


def is_twin(Nm, Np):
    p, q = sorted((abs(Nm), abs(Np)))
    return q - p == 2 and sp.isprime(p) and sp.isprime(q)


def main():
    say('# Session 165 part 3: the unit plane (session165c.py)'); say()

    # ---------------- 1. the equation, gated on the rows on file
    say('## 1. A_2 on the unit plane, gated on the rows on file'); say()
    reading = ((107, 109), (269, 271))
    data = []
    for pr, Aa, Bb, Zc in A.load_rows():
        if pr in reading:
            data.append((pr, A.coords_of_row(Zc)))
    ok = 0; nrow = 0
    for pr, c in data:
        if all(x == y for x, y in zip(S.conjF(c['g']), c['g'])):
            t = S.tb([Fraction(x) for x in c['g']]); t = tuple(int(x) for x in t)
            z = tuple(c['z'])
            sig, dl, a, b = image(z, t)
            nrow += 1
            if sig == tuple(c['sig']) and dl == tuple(c['dl']) and n1(a) + n1(b) == 2 and (n1(a), n1(b)) == (c['Nm'], c['Np']):
                ok += 1
    say('- Rows on the unit plane: %d; sigma, delta, the members and N_1(a) + N_1(b) = 2 reproduced from (z, t): %d.' % (nrow, ok))
    say()

    # ---------------- 2. the columns and their conjugates
    say('## 2. The Galois conjugates of the columns X / theta_2'); say()
    col = (-1, 0, 1, 0, -1, 0, 1, 0, -1)
    e = A.k2_elem(col)
    say('| m (zeta_27 -> zeta_27^m) | 1/theta_2 conjugate in basis 1, c_1 .. c_8 | plane k (g = t zeta_9^k, t real) | z | t | line |')
    say('|---|---|---|---|---|---|')
    for m in (1, 2, 4, 5, 7, 8, 10, 11, 13):
        em = R27.sub_pow(e, m)
        Zc = k27_to_basis(em)
        c = A.coords_of_row(Zc)
        kk = None
        for k in range(9):
            tt = S.fm(c['g'], R9.mono(-k))
            if S.conjF(tt) == tt:
                kk = k; tq = S.tb(tt); break
        z = tuple(c['z'])
        line = 'z = -t' if tuple(-Fraction(x) for x in tq) == tuple(Fraction(x) for x in z) else (
            'z = t' if tuple(Fraction(x) for x in tq) == tuple(Fraction(x) for x in z) else 'off the cone')
        say('| %d | %s | %s | %s | %s | %s |' % (m, A.tfmt(Zc), kk, A.tfmt(z), S.ffmt(tq), line))
    say()

    # ---------------- 3. UHY on the points on file in the nine planes
    say('## 3. UHY on the points on file in the nine planes'); say()
    say('| k | points (distinct Z) | sigma values off the cone | sigma values with two or more points | of them not a mirror pair |')
    say('|---|---|---|---|---|')
    breaks = []
    for k in range(9):
        pts = {}
        for pr, c in data:
            tt = S.fm(c['g'], R9.mono(-k))
            if S.conjF(tt) == tt:
                pts[tuple(c['Z'])] = (pr, c, S.tb(tt))
        bys = defaultdict(list)
        for Z, (pr, c, tt) in pts.items():
            if tuple(c['sig']) != (1, 0, 0):
                bys[tuple(c['sig'])].append((Z, pr, c, tt))
        multi = [s for s, v in bys.items() if len(v) > 1]
        nonmirror = 0
        for s in multi:
            v = bys[s]
            for (Z1, p1, c1, t1), (Z2, p2, c2, t2) in itertools.combinations(v, 2):
                if tuple(-x for x in Z1) != Z2:
                    nonmirror += 1; breaks.append((k, s, Z1, Z2, p1, p2))
        say('| %d | %d | %d | %d | %d |' % (k, len(pts), len(bys), len(multi), nonmirror))
    say()
    for k, s, Z1, Z2, p1, p2 in breaks:
        say('- Break on file: plane k = %d, sigma = %s: Z = %s (%s) and Z = %s (%s).' % (k, A.tfmt(s), A.tfmt(Z1), p1, A.tfmt(Z2), p2))
    if not breaks:
        say('- On file: every sigma != 1 carries at most one point per plane up to the mirror.')
    say()

    # ---------------- 4. the one enumeration
    say('## 4. The one enumeration: z, t in O_1, coordinates in [-%d, %d] (11^6 = 1771561 pairs)' % (BOX, BOX)); say()
    rng = np.arange(-BOX, BOX + 1, dtype=np.int64)
    grid = np.array(list(itertools.product(rng, rng, rng)), dtype=np.int64)  # 1331 x 3
    one = np.array([1, 0, 0], dtype=np.int64)
    hits = []
    nA2 = 0
    for zi in range(len(grid)):
        z = np.broadcast_to(grid[zi], grid.shape)
        T = grid
        a = phiv(one - z, T); b = phiv(one + z, -T)
        s = n1v(a) + n1v(b)
        idx = np.nonzero(s == 2)[0]
        for i in idx:
            zt = tuple(int(x) for x in grid[zi]); tt = tuple(int(x) for x in grid[i])
            sig, dl, aa, bb = image(zt, tt)
            Nm, Np = n1(aa), n1(bb)
            assert Nm + Np == 2
            nA2 += 1
            hits.append((zt, tt, sig, dl, Nm, Np))
    say('- Points of A_2 (N_1(a) + N_1(b) = 2, exact) in the box: %d.' % nA2)
    twins = [h for h in hits if is_twin(h[4], h[5])]
    say('- Twin points among them (members -+p, +-(p + 2), both prime): %d.' % len(twins))
    say()
    say('Every twin point in full (x = z - t, y = z + t; Z in basis 1, c_1 .. c_8; the gate column checks Z with session163a):'); say()
    say('| z | t | x | y | cone | Z | sigma | delta | members | gate |')
    say('|---|---|---|---|---|---|---|---|---|---|')
    for zt, tt, sig, dl, Nm, Np in sorted(twins, key=lambda h: (sorted((abs(h[4]), abs(h[5]))), h[2], h[0], h[1])):
        x = sub(zt, tt); y = add(zt, tt)
        cone = 'x = 0 (z = t)' if not any(x) else ('y = 0 (z = -t)' if not any(y) else 'off')
        Zc = Zof(zt, tt)
        c = A.coords_of_row(Zc)
        gate = all(c['ok'].values()) and tuple(c['sig']) == sig and tuple(c['dl']) == dl and (c['Nm'], c['Np']) == (Nm, Np)
        say('| %s | %s | %s | %s | %s | %s | %s | %s | %d, %d | %s |' % (A.tfmt(zt), A.tfmt(tt), A.tfmt(x), A.tfmt(y), cone,
                                                                     A.tfmt(Zc), A.tfmt(sig), A.tfmt(dl), Nm, Np, gate))
    say()
    # UHY on the enumeration
    bys = defaultdict(list)
    for h in twins:
        if h[2] != (1, 0, 0):
            bys[h[2]].append(h)
    brk = []
    for s, v in bys.items():
        for h1, h2 in itertools.combinations(v, 2):
            if sc(-1, h1[0]) != h2[0] or sc(-1, h1[1]) != h2[1]:
                brk.append((s, h1, h2))
    say('- UHY on the enumeration: sigma values != 1 carrying twin points: %d; with two points that are not mirrors: %d.' % (
        len(bys), len(set(b[0] for b in brk))))
    for s, h1, h2 in brk:
        say('  - Break: sigma = %s: (z, t) = %s, %s (members %d, %d) and %s, %s (members %d, %d); delta %s and %s.' % (
            A.tfmt(s), A.tfmt(h1[0]), A.tfmt(h1[1]), h1[4], h1[5], A.tfmt(h2[0]), A.tfmt(h2[1]), h2[4], h2[5],
            A.tfmt(h1[3]), A.tfmt(h2[3])))
    say()
    # all A_2 points by member pair (not a result; listed so the twin rows sit in context)
    from collections import Counter
    cnt = Counter(tuple(sorted((abs(h[4]), abs(h[5])))) for h in hits)
    say('- All points of A_2 in the box: %d distinct |member| pairs; the pair (1, 1): %d points; pairs with a member of '
        'absolute value 1 or 3: %d points.' % (len(cnt), cnt.get((1, 1), 0),
                                               sum(v for k, v in cnt.items() if k[0] in (1, 3))))
    say()
    with open(os.path.join(HERE, 'session165c_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
