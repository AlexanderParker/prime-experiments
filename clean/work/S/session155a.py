# Session 155, line S: the lift set L = {d in O_1 : 3d - A d^3 in A_1} at beta = 1, for the S-type A = lambda = 2 - theta
# and its conjugates, and the T-type A = 2 + theta = c_4^2 and its conjugates.
# Exact integer arithmetic in Z[theta], theta^3 = 3 theta - 1; power basis (a0, a1, a2) = a0 + a1 theta + a2 theta^2;
# c-basis (y0, y1, y2) = y0 + y1 c_1 + y2 c_2, c_1 = theta, c_2 = theta^2 - 2.
# Modes: box [B] (all four sets ... default B = 8), curves (lines and conics through u inside L).
import os, sys, math, itertools
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def save(name):
    with open(os.path.join(HERE, 'session155a_%s.txt' % name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


def mul(p, q):
    r = [0] * 5
    for i in range(3):
        for j in range(3):
            r[i + j] += p[i] * q[j]
    # theta^3 = 3 theta - 1, theta^4 = 3 theta^2 - theta
    return (r[0] - r[3], r[1] + 3 * r[3] - r[4], r[2] + 3 * r[4])


def add(*ps):
    return tuple(sum(t) for t in zip(*ps))


def sc(k, p):
    return tuple(k * a for a in p)


def to_c(p):
    return (p[0] + 2 * p[2], p[1], p[2])


def from_c(y):
    return (y[0] - 2 * y[2], y[1], y[2])


def norm(p):
    c0 = p; c1 = mul(p, (0, 1, 0)); c2 = mul(p, (0, 0, 1))
    M = [[c0[i], c1[i], c2[i]] for i in range(3)]
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def inA1(p):
    y = to_c(p)
    return y[0] * y[0] == y[1] * y[1] - y[1] * y[2] + y[2] * y[2]


def gal(p):
    # sigma: theta -> c_2 = theta^2 - 2
    s = (-2, 0, 1)
    return add((p[0], 0, 0), sc(p[1], s), sc(p[2], mul(s, s)))


ONE = (1, 0, 0)
LAM = (2, -1, 0)                 # 2 - theta
AT = (2, 1, 0)                   # 2 + theta
C4 = (2, -1, -1)                 # c_4 = 2 - theta - theta^2


def F(A, d):
    return add(sc(3, d), sc(-1, mul(A, mul(d, mul(d, d)))))


def emb(p, k):
    th = 2 * math.cos(2 * math.pi * k / 9)
    return p[0] + p[1] * th + p[2] * th * th


def from_emb(vals):
    import numpy as np
    V = np.array([[1, 2 * math.cos(2 * math.pi * k / 9), (2 * math.cos(2 * math.pi * k / 9)) ** 2] for k in (1, 2, 4)])
    a = np.linalg.solve(V, np.array(vals))
    r = tuple(int(round(t)) for t in a)
    assert max(abs(t - s) for t, s in zip(a, r)) < 1e-8, a
    return r


def cyclo():
    out = {}
    for a in (1, 2, 4):
        for b in (1, 2, 4):
            r = from_emb([math.sin(2 * math.pi * a * k / 9) / math.sin(2 * math.pi * b * k / 9) for k in (1, 2, 4)])
            for sg in (1, -1):
                out.setdefault(sc(sg, r), '%sr(%d,%d)' % ('-' if sg < 0 else '', a, b))
    return out


def fac(N):
    N = abs(int(N))
    if N < 2:
        return str(N)
    return ' * '.join('%d^%d' % (p, e) if e > 1 else str(p) for p, e in sorted(sp.factorint(N).items()))


def v3(y):
    k = 0
    while y and y % 3 == 0:
        y //= 3; k += 1
    return k


def twin(a, b):
    lo, hi = sorted((abs(a), abs(b)))
    if hi - lo != 2 or (lo + 1) % 6 or not (sp.isprime(lo) and sp.isprime(hi)):
        return '-'
    y = (lo + 1) // 6
    return 'twin, y = %d, level %d' % (y, v3(y))


def sets():
    S3 = (1, 1, 0)                                   # 1 + theta = s_3
    tT = None
    # t = -1/c_4: c_4 is a unit of norm -1; its inverse from the embeddings
    tT = from_emb([-1 / emb(C4, k) for k in (1, 2, 4)])
    out = []
    A = LAM; tow = S3
    for j, nm in enumerate(("L (A = lambda = 2 - theta)", "L' (A = sigma lambda = 2 - c_2)", "L'' (A = sigma^2 lambda = 2 - c_4)")):
        out.append((nm, A, tow)); A = gal(A); tow = gal(tow)
    A = AT; tow = tT
    for j, nm in enumerate(("L_T (A = 2 + theta = c_4^2)", "L_T' (A = 2 + c_2)", "L_T'' (A = 2 + c_4)")):
        out.append((nm, A, tow)); A = gal(A); tow = gal(tow)
    return out


def on_line(d, w):
    # d = m w for an integer m (w primitive in the c-basis)
    yd, yw = to_c(d), to_c(w)
    k = next(i for i in range(3) if yw[i])
    if yd[k] % yw[k]:
        return None
    m = yd[k] // yw[k]
    return m if all(yd[i] == m * yw[i] for i in range(3)) else None


def gate():
    say('## Gate')
    th = (0, 1, 0)
    say('- theta^3 - 3 theta + 1 = %s (want 0); N(theta) = %d (want -1); N(lambda) = %d (want 3); N(2 + theta) = %d (want 1)' % (
        add(mul(th, mul(th, th)), sc(-3, th), ONE), norm(th), norm(LAM), norm(AT)))
    say('- c_4^2 = %s (want 2 + theta = %s); lambda = -mu^2 checked through mu^2 = c_8 - 2 = theta - 2: %s' % (
        mul(C4, C4), AT, add(th, (-2, 0, 0)) == sc(-1, LAM)))
    u = (-1, 1, 0)
    Y = F(LAM, u)
    say('- u = theta - 1: in A_1 %s, members %d, %d; F(u) = %s (c-basis), in A_1 %s' % (
        inA1(u), norm(add(ONE, sc(-1, u))), norm(add(ONE, u)), to_c(Y), inA1(Y)))
    say('- F(u) at sigma lambda: in A_1 %s; at sigma^2 lambda: in A_1 %s (the manager: yes, no)' % (
        inA1(F(gal(LAM), u)), inA1(F(gal(gal(LAM)), u))))
    say('- e_2 against the embeddings at 5 points: %s' % all(
        abs(3 * (to_c(p)[0] ** 2 - to_c(p)[1] ** 2 + to_c(p)[1] * to_c(p)[2] - to_c(p)[2] ** 2)
            - sum(emb(p, i) * emb(p, j) for i, j in ((1, 2), (1, 4), (2, 4)))) < 1e-6
        for p in ((1, 2, 3), (-2, 5, 1), (0, 1, 0), (7, -3, 2), (1, 1, 1))))
    say()


def box(B):
    say('# Session 155: the lift sets at beta = 1 in the box d in [-%d, %d]^3 (c-basis) (session155a.py box %d)' % (B, B, B)); say()
    gate()
    cy = cyclo()
    say('Cyclotomic units +-r(a, b) = +-(zeta^a - zeta^-a)/(zeta^b - zeta^-b), a, b in {1, 2, 4} (c-basis): ' +
        '; '.join('%s = %s' % (cy[k], to_c(k)) for k in sorted(cy, key=lambda k: cy[k]) if not cy[k].startswith('-')))
    say()
    rng = range(-B, B + 1)
    for nm, A, tow in sets():
        pts = []
        for y in itertools.product(rng, repeat=3):
            d = from_c(y)
            if inA1(F(A, d)):
                pts.append(d)
        say('## %s: A = %s (c-basis), tower line Z %s; %d points in the box (0 included)' % (nm, to_c(A), to_c(tow), len(pts)))
        say('| d (c-basis) | N(d) | on the tower (m) | unit | cyclotomic | F(d) (c-basis) | N(1 - F), N(1 + F) | factorizations | pair |')
        say('|---|---|---|---|---|---|---|---|---|')
        off = 0; offnonunit = 0; unit_noncy = 0
        for d in sorted(pts, key=lambda p: (sum(abs(t) for t in to_c(p)), to_c(p))):
            Nd = norm(d); m = on_line(d, tow); Y = F(A, d)
            a, b = norm(add(ONE, sc(-1, Y))), norm(add(ONE, Y))
            lab = cy.get(d, '-')
            if m is None:
                off += 1; offnonunit += (abs(Nd) != 1); unit_noncy += (abs(Nd) == 1 and lab == '-')
            say('| %s | %d | %s | %s | %s | %s | %d, %d | %s ; %s | %s |' % (
                to_c(d), Nd, m if m is not None else '-', abs(Nd) == 1, lab, to_c(Y), a, b, fac(a), fac(b), twin(a, b)))
        say()
        say('Off the tower: %d points; of these not units: %d; units outside the 14 cyclotomic r: %d.' % (off, offnonunit, unit_noncy))
        say()
    save('box%d' % B)


def curves():
    say('# Session 155: lines and conics through u = theta - 1 inside L (session155a.py curves)'); say()
    u = from_c((-1, 1, 0))
    inL = lambda d: inA1(F(LAM, d))
    lines = []
    for e in itertools.product(range(-4, 5), repeat=3):
        if not any(e):
            continue
        ep = from_c(e)
        if all(inL(add(u, sc(m, ep))) for m in (1, -1, 2, -2, 3, -3)):
            lines.append(e)
    say('Lines u + m e, e in [-4, 4]^3 \\ 0 (728 directions), in L for m = +-1, +-2, +-3 (with m = 0, 7 values of a degree-6 polynomial): %d.' % len(lines))
    for e in lines:
        say('- e = %s' % (e,))
    part = 0; conics = []
    for e in itertools.product(range(-2, 3), repeat=3):
        ep = from_c(e)
        for f in itertools.product(range(-2, 3), repeat=3):
            if not any(f):
                continue
            fp = from_c(f)
            pt = lambda m: add(u, sc(m, ep), sc(m * m, fp))
            if inL(pt(1)) and inL(pt(-1)):
                part += 1
                if all(inL(pt(m)) for m in list(range(2, 20)) + [-2, -3]):
                    conics.append((e, f))
    say('Conics u + m e + m^2 f, e in [-2, 2]^3, f in [-2, 2]^3 \\ 0 (15500 pairs): %d pass m = +-1; %d pass m = -3..19 (20 values of a degree-18 polynomial).' % (part, len(conics)))
    for e, f in conics:
        say('- e = %s, f = %s' % (e, f))
    say()
    # the m = +-1 survivors: which points they pass through
    save('curves')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'box':
        box(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        curves()
