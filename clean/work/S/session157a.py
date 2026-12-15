# Session 157, line S: window points of A_v by lattice enumeration. pi = 1 - Z runs over the coset
# C(P, Q) = {pi in P, pi = 2 mod Q} (P above p, Q above p'), enumerated completely by T2(pi) <= B (closest-vector
# enumeration on the LLL-reduced lattice PQ), with the norm conditions |N(pi)| = p, |N(2 - pi)| = p' tested on each.
# Usage: session157a.py v p p' B [mode]   mode = pair (default) | genP (pi in P, |N(pi)| = p) | genQ (pi in 2 + Q, |N(2 - pi)| = p')
import os, sys, math, time
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
x = sp.symbols('x')
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def field(v):
    p = x
    for _ in range(v):
        p = sp.expand(p ** 3 - 3 * p)
    m = sp.Poly(p + 1, x)
    n = 3 ** v; Q = 3 ** (v + 1)
    Js = [J for J in range(1, Q // 2 + 1) if J % 3]
    E = np.array([[1.0] + [2 * math.cos(2 * math.pi * k * J / Q) for k in range(1, n)] for J in Js])
    C = [sp.Integer(1)]
    a, b = sp.Integer(2), x
    for k in range(1, n):
        C.append(b); a, b = b, sp.expand(x * b - a)
    return dict(v=v, n=n, m=m, E=E, C=C, mc=[int(c) for c in m.all_coeffs()])


def roots_mod(F, p):
    mc = F['mc']
    out = []
    for r in range(p):
        acc = 0
        for c in mc:
            acc = (acc * r + c) % p
        if acc == 0:
            out.append(r)
    return out


def cvals(F, r, p):
    n = F['n']; t = [2 % p, r % p]
    for k in range(2, n):
        t.append((r * t[-1] - t[-2]) % p)
    return [1] + t[1:n]


def crt(a, p, b, q):
    return (a + p * ((b - a) * pow(p, -1, q) % q)) % (p * q)


def lattice(F, conds):
    """conds: list of (r, p, target). Returns integer basis rows (n x n), the coset representative a0, modulus M."""
    n = F['n']; M = 1; t = [0] * n; tgt = 0
    for r, p, target in conds:
        cv = cvals(F, r, p)
        t = [crt(t[k], M, cv[k], p) for k in range(n)] if M > 1 else cv[:]
        tgt = crt(tgt, M, target % p, p) if M > 1 else target % p
        M *= p
    basis = [[M] + [0] * (n - 1)]
    for k in range(1, n):
        row = [0] * n; row[k] = 1; row[0] = (-t[k]) % M
        basis.append(row)
    a0 = [tgt] + [0] * (n - 1)
    return basis, a0, M


def lll(Bint, E, delta=0.99):
    Bint = [row[:] for row in Bint]; n = len(Bint)
    def emb(row):
        return E @ np.array(row, dtype=float)
    V = [emb(r) for r in Bint]
    def gso():
        Bs = []; mu = np.zeros((n, n))
        for i in range(n):
            w = V[i].copy()
            for j in range(i):
                mu[i, j] = V[i] @ Bs[j] / (Bs[j] @ Bs[j])
                w = w - mu[i, j] * Bs[j]
            Bs.append(w)
        return Bs, mu
    Bs, mu = gso(); k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q:
                Bint[k] = [a - q * b for a, b in zip(Bint[k], Bint[j])]
                V[k] = V[k] - q * V[j]
                Bs, mu = gso()
        if Bs[k] @ Bs[k] >= (delta - mu[k, k - 1] ** 2) * (Bs[k - 1] @ Bs[k - 1]):
            k += 1
        else:
            Bint[k], Bint[k - 1] = Bint[k - 1], Bint[k]; V[k], V[k - 1] = V[k - 1], V[k]
            Bs, mu = gso(); k = max(k - 1, 1)
    return Bint


def enumerate_cvp(Bint, E, a0, R):
    """all integer x with |E (a0 + x Bint)|^2 <= R; yields (T2, embedding vector, coefficient vector)"""
    n = len(Bint)
    Bv = np.array([E @ np.array(r, dtype=float) for r in Bint])
    t = -(E @ np.array(a0, dtype=float))
    Bs = np.zeros_like(Bv); mu = np.zeros((n, n))
    for i in range(n):
        w = Bv[i].copy()
        for j in range(i):
            mu[i, j] = Bv[i] @ Bs[j] / (Bs[j] @ Bs[j]); w -= mu[i, j] * Bs[j]
        Bs[i] = w
    bb = np.array([b @ b for b in Bs])
    tau = np.array([t @ Bs[i] / bb[i] for i in range(n)])
    mu_l = mu.tolist(); bb_l = bb.tolist(); tau_l = tau.tolist()
    xs = [0] * n; out = []; nodes = [0]

    def rec(i, rho):
        c = tau_l[i] - sum(xs[j] * mu_l[j][i] for j in range(i + 1, n))
        rem = R - rho
        if rem < 0:
            return
        half = math.sqrt(rem / bb_l[i])
        lo = math.ceil(c - half); hi = math.floor(c + half)
        for xi in range(lo, hi + 1):
            nodes[0] += 1
            r2 = rho + (xi - c) ** 2 * bb_l[i]
            if r2 > R:
                continue
            xs[i] = xi
            if i == 0:
                out.append(list(xs))
            else:
                rec(i - 1, r2)
        xs[i] = 0

    rec(n - 1, 0.0)
    res = []
    A0 = np.array(a0, dtype=object); Bo = np.array(Bint, dtype=object)
    for xv in out:
        coef = A0 + np.array(xv, dtype=object) @ Bo
        ev = E @ np.array(coef, dtype=float)
        res.append((float(ev @ ev), ev, [int(c) for c in coef]))
    return res, nodes[0]


def exact_norm(F, coef):
    f = sum(int(c) * F['C'][k] for k, c in enumerate(coef) if c)
    return int(sp.resultant(F['m'].as_expr(), sp.expand(f), x))


def main():
    v, p, pp, B = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else 'pair'
    F = field(v); n = F['n']; E = F['E']
    rP = roots_mod(F, p); rQ = roots_mod(F, pp)
    say('# Session 157: v = %d, pair (%d, %d), mode %s, T2 bound %g (session157a.py %s)' % (v, p, pp, mode, B, ' '.join(sys.argv[1:])))
    say('roots of the minimal polynomial: %d mod %d, %d mod %d; AM-GM floor n|N|^(2/n): %.2f for %d, %.2f for %d' % (
        len(rP), p, len(rQ), pp, n * p ** (2 / n), p, n * pp ** (2 / n), pp))
    say()
    r0 = rP[0]
    if mode == 'pair':
        jobs = [('Q: theta = %d mod %d' % (s, pp), [(r0, p, 0), (s, pp, 2)]) for s in rQ]
    elif mode == 'genP':
        jobs = [('P alone', [(r0, p, 0)])]
    else:
        jobs = [('2 + Q: theta = %d mod %d' % (rQ[0], pp), [(rQ[0], pp, 2)])]
    say('P: theta = %d mod %d (one Galois orbit).' % (r0, p))
    say('| coset | lattice points with T2 <= B | nodes | min T2 | min T2 with |N(pi)| = %d | min T2 with |N(2 - pi)| = %d | window points |' % (p, pp))
    say('|---|---|---|---|---|---|---|')
    found = []; t0 = time.time()
    for name, conds in jobs:
        basis, a0, M = lattice(F, conds)
        Bred = lll(basis, E)
        res, nodes = enumerate_cvp(Bred, E, a0, B)
        mP = mQ = None; wp = 0
        for T2, ev, coef in res:
            N1 = float(np.prod(ev)); N2 = float(np.prod(2 - ev))
            gP = abs(abs(N1) - p) < 1e-6 * p; gQ = abs(abs(N2) - pp) < 1e-6 * pp
            if gP and (mP is None or T2 < mP):
                mP = T2
            if gQ and (mQ is None or T2 < mQ):
                mQ = T2
            if (mode == 'pair' and gP and gQ) or (mode == 'genP' and gP) or (mode == 'genQ' and gQ):
                e1 = exact_norm(F, coef); e2 = exact_norm(F, [2 - coef[0]] + [-c for c in coef[1:]])
                found.append((name, T2, coef, e1, e2)); wp += 1
        mt = min((r[0] for r in res), default=None)
        say('| %s | %d | %d | %s | %s | %s | %d |' % (name, len(res), nodes, '%.2f' % mt if mt is not None else '-',
                                                    '%.2f' % mP if mP is not None else '-', '%.2f' % mQ if mQ is not None else '-', wp))
    say()
    say('Time %.0f s.' % (time.time() - t0))
    say()
    say('## Points found (pi = 1 - Z; exact norms N(pi) = N(1 - Z), N(2 - pi) = N(1 + Z))')
    say('| coset | T2(pi) | Z = 1 - pi (c-basis) | N(1 - Z) | N(1 + Z) |'); say('|---|---|---|---|---|')
    for name, T2, coef, e1, e2 in sorted(found, key=lambda f: f[1]):
        Z = [1 - coef[0]] + [-c for c in coef[1:]]
        say('| %s | %.2f | %s | %d | %d |' % (name, T2, Z, e1, e2))
    say()
    if v == 2 and mode == 'pair':
        rows = []
        with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
            for line in f:
                a = [int(t) for t in line.split()]
                if sorted((abs(a[0]), abs(a[1]))) == sorted((p, pp)):
                    Z = a[2:] if abs(a[0]) == p else [-t for t in a[2:]]
                    pi = [1 - Z[0]] + [-t for t in Z[1:]]
                    ev = E @ np.array(pi, dtype=float)
                    rows.append((tuple(Z), float(ev @ ev)))
        rs = {r[0] for r in rows}
        say('Rows of session152a_pts2.txt for this pair: %d; min T2(pi) over the rows %.2f; points found here that are rows: %d of %d.' % (
            len(rows), min(r[1] for r in rows), sum(1 for f in found if tuple([1 - f[2][0]] + [-c for c in f[2][1:]]) in rs), len(found)))
        cvP = cvals(F, r0, p)
        fz = {tuple([1 - f[2][0]] + [-c for c in f[2][1:]]) for f in found}
        inP = [r for r in rows if r[1] <= B and sum((1 - r[0][0] if k == 0 else -r[0][k]) * cvP[k] for k in range(n)) % p == 0]
        say('Completeness gate: rows with pi in P (theta = %d mod %d) and T2(pi) <= B: %d; of these found by the enumeration: %d.' % (
            r0, p, len(inP), sum(1 for r in inP if r[0] in fz)))
    tag = '%s_v%d_%d_%d_B%d' % (mode, v, p, pp, int(B))
    with open(os.path.join(HERE, 'session157a_%s.txt' % tag), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
