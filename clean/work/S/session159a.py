# Session 159, line S: window points by unit steering. x = eps * pi, pi a generator of a prime P above p (taken from the
# sparse coset search of session158b), eps a cyclotomic unit: Babai on the LLL-reduced log lattice of u_a = s_a / s_1 toward
# the constant target log(p)/n, then every move of at most two reduced steps and both signs; the congruence x = 2 mod Q is
# read by discrete logarithms in F_(p+2) at every root s; congruent candidates with |N(2 - x)| = p + 2 are checked exactly.
# Modes: gens v p  (generators of P from the coset search; writes session159a_gens_v<v>_<p>.txt)
#        steer v p [R]  (R perturbed targets besides the constant one, seed 159)
#        gate3 [R]  (gens + steer for the 14 window twins of level >= 3)
import os, sys, math, time, itertools
import numpy as np
import flint
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session158b import halves, half_values, roots_theta, cvals, Exact

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def gens(v, p, maxhalf=3, limit=None):
    """generators pi = 1 - Z of P (theta = r0 mod p) among the coset matches of session158b; returns list of term lists"""
    pp = p + 2; N = 3 ** (v + 1); H = (N - 1) // 2; M = p * pp
    rP = roots_theta(v, p); rQ = roots_theta(v, pp)
    idx, sg = halves(H, maxhalf); E = Exact(v)
    aP = half_values(idx, sg, cvals(rP[0], p, H), p); inv = pow(p, -1, pp)
    T = (1 % p + p * ((((-1) % pp) - 1 % p) % pp * inv % pp)) % M
    found = {}; lp = math.log(p)
    for s in rQ:
        aQ = half_values(idx, sg, cvals(s, pp, H), pp)
        val = (aP + p * (((aQ - aP) % pp) * inv % pp)) % M
        order = np.argsort(val, kind='stable'); sv = val[order]
        need = (T - val) % M
        lo = np.searchsorted(sv, need, 'left'); hi = np.searchsorted(sv, need, 'right')
        hit = hi > lo
        if not hit.any():
            continue
        b_idx = order[np.concatenate([np.arange(l, h) for l, h in zip(lo[hit], hi[hit])])]
        a_idx = np.repeat(np.arange(len(val))[hit], (hi - lo)[hit])
        keep = a_idx < b_idx; a_idx, b_idx = a_idx[keep], b_idx[keep]
        IA = idx[a_idx].astype(np.int32); IB = idx[b_idx].astype(np.int32)
        clash = np.zeros(len(a_idx), dtype=bool)
        for u in range(3):
            for w in range(3):
                clash |= (IA[:, u] >= 0) & (IA[:, u] == IB[:, w])
        a_idx, b_idx = a_idx[~clash], b_idx[~clash]
        for c0 in range(0, len(a_idx), 200000):
            A = a_idx[c0:c0 + 200000]; B = b_idx[c0:c0 + 200000]
            Z = np.zeros((len(A), len(E.J)))
            for X in (A, B):
                for u in range(3):
                    k = idx[X, u]
                    Z += sg[X, u].astype(float)[:, None] * E.C[np.where(k >= 0, k, 0)]
            l1 = np.sum(np.log(np.abs(1 - Z) + 1e-300), axis=1)
            for j in np.where(np.abs(l1 - lp) < 1e-6)[0]:
                terms = tuple(sorted((int(idx[X, u]), int(sg[X, u])) for X in (A[j], B[j]) for u in range(3) if idx[X, u] >= 0))
                key = tuple(np.round(1 - Z[j], 6))
                if key in found:
                    continue
                n1 = E.norm(1, [(k, -t) for k, t in terms])
                if abs(n1) == p:
                    found[key] = (terms, n1, float(np.sum((1 - Z[j]) ** 2)))
        if limit and len(found) >= limit:
            break
    return rP[0], list(found.values())


class Field:
    def __init__(self, v):
        self.v = v; self.N = 3 ** (v + 1); self.n = 3 ** v; self.H = (self.N - 1) // 2
        self.J = np.array([J for J in range(1, self.H + 1) if J % 3])
        self.C = np.array([[2 * math.cos(2 * math.pi * k * J / self.N) for J in self.J] for k in range(self.H + 1)])
        self.Eb = np.vstack([np.ones(self.n)] + [self.C[k] for k in range(1, self.n)]).T   # rows J, columns basis 1, c_1..c_(n-1)
        x = flint.fmpz_poly([0, 1]); t = x
        for _ in range(v):
            t = t * t * t - 3 * t
        self.m = t + 1
        self.cpoly = [flint.fmpz_poly([2]), x]
        for k in range(2, self.n):
            self.cpoly.append(x * self.cpoly[-1] - self.cpoly[-2])
        self.A = [a for a in range(2, self.H + 1) if a % 3]
        self.ulog = np.array([np.log(np.abs(np.sin(2 * np.pi * a * self.J / self.N) / np.sin(2 * np.pi * self.J / self.N))) for a in self.A])
        self.uneg = np.array([(np.sin(2 * np.pi * a * self.J / self.N) / np.sin(2 * np.pi * self.J / self.N)) < 0 for a in self.A]).astype(np.int64)

    def norm_coords(self, a):
        f = flint.fmpz_poly([int(a[0])])
        for k in range(1, self.n):
            if a[k]:
                f += int(a[k]) * self.cpoly[k]
        return int(self.m.resultant(f % self.m))


def unit_mod(F, a, cv, q):
    """u_a = s_a / s_1 = c_(a-1) + c_(a-3) + ... (+ 1 if a odd) at a root, mod q"""
    t = 1 if a % 2 else 0
    for k in range(a - 1, 0, -2):
        t += int(cv[k])
    return t % q


def steer(v, p, gl, R=20, out_rows=None, quiet=False):
    F = Field(v); n = F.n; pp = p + 2; order = pp - 1
    g = sp.primitive_root(pp); dl = np.zeros(pp, dtype=np.int64); t = 1
    for e in range(order):
        dl[t] = e; t = t * g % pp
    rQ = roots_theta(v, pp)
    cvQ = [cvals(s, pp, F.H) for s in rQ]
    dlu = np.array([[dl[unit_mod(F, a, cv, pp)] for cv in cvQ] for a in F.A], dtype=np.int64)    # (n-1) x n roots
    dl2 = int(dl[2])
    # LLL of the log lattice
    sc = 2 ** 30
    Mi = flint.fmpz_mat([[int(round(t * sc)) for t in row] for row in F.ulog])
    red, Tm = Mi.lll(transform=True)
    U = np.array([[int(Tm[i, j]) for j in range(n - 1)] for i in range(n - 1)], dtype=object)
    Rb = np.array((U.astype(float)) @ F.ulog)
    Rsg = np.array((U @ F.uneg.astype(object)) % 2, dtype=np.int64)       # parity of negative factors per reduced unit and J
    Wd = np.array((U @ dlu.astype(object)) % order, dtype=np.int64)       # dl of the reduced units at each root
    Bs = np.zeros_like(Rb); mu = np.zeros((n - 1, n - 1))
    for i in range(n - 1):
        w = Rb[i].copy()
        for j in range(i):
            mu[i, j] = Rb[i] @ Bs[j] / (Bs[j] @ Bs[j]); w -= mu[i, j] * Bs[j]
        Bs[i] = w
    bb = np.array([b @ b for b in Bs])
    covr = float(np.sqrt(np.sum(bb) / 4))
    if not quiet:
        say('unit lattice: %d cyclotomic units u_a, LLL-reduced; reduced log-basis lengths %.3f .. %.3f; Babai error bound sqrt(sum |b*|^2)/2 = %.3f' % (
            n - 1, float(np.sqrt(min(r @ r for r in Rb))), float(np.sqrt(max(r @ r for r in Rb))), covr))
    rng = np.random.default_rng(159)
    targets = [np.full(n, math.log(p) / n)]
    for _ in range(R):
        z = rng.normal(0, 0.5, n); targets.append(targets[0] + z - z.mean())
    # the moves: none, one step, two steps
    moves = [()] + [((b, s),) for b in range(n - 1) for s in (1, -1)] + \
            [((b1, s1), (b2, s2)) for b1 in range(n - 1) for b2 in range(b1 + 1, n - 1) for s1 in (1, -1) for s2 in (1, -1)]
    D = np.zeros((len(moves), n - 1), dtype=np.int64)
    for i, mv in enumerate(moves):
        for b, s in mv:
            D[i, b] = s
    Dpar = np.abs(D) % 2
    lq = math.log(pp)
    stats = []; windows = []
    for gi, (terms, npi, t2) in enumerate(gl):
        pi = 1 - sum(t * F.C[k] for k, t in terms)
        lpi = np.log(np.abs(pi)); spi = (pi < 0).astype(np.int64)
        dlpi = np.array([dl[(1 - sum(t * int(cv[k]) for k, t in terms)) % pp] for cv in cvQ], dtype=np.int64)
        for ti, Tt in enumerate(targets):
            w = Tt - lpi
            k = np.zeros(n - 1); r = w.copy()
            for i in range(n - 2, -1, -1):
                k[i] = round(r @ Bs[i] / bb[i]); r = r - k[i] * Rb[i]
            k = k.astype(np.int64)
            logx = lpi + k @ Rb + D @ Rb                                    # candidates x J
            neg = (spi + k @ Rsg + Dpar @ Rsg) % 2
            dlx = (dlpi[None, :] + (k @ Wd) % order + (D @ Wd)) % order       # candidates x roots
            best = None; ncong = 0
            for e in (0, 1):
                sgn = np.where((neg + e) % 2 == 1, -1.0, 1.0)
                x = sgn * np.exp(logx)
                f = np.sum(np.log(np.abs(2 - x)), axis=1)
                cong = np.any((dlx + e * (order // 2)) % order == dl2, axis=1)
                ncong += int(cong.sum())
                for i in np.where(cong)[0]:
                    kk = math.exp(f[i] - lq)
                    if best is None or kk < best[0]:
                        best = (kk, ti, e)
                    if abs(kk - 1) < 1e-3:
                        a = np.linalg.solve(F.Eb, x[i]); ar = np.round(a).astype(np.int64)
                        if np.max(np.abs(a - ar)) > 1e-4:
                            continue
                        n1 = F.norm_coords(ar); b2 = -ar.copy(); b2[0] += 2; n2 = F.norm_coords(b2)
                        windows.append((gi, ti, e, moves[i], n1, n2, [int(t) for t in ar], float(x[i] @ x[i])))
            stats.append((gi, ti, int(np.abs(k).sum()), ncong, best))
    return stats, windows, len(moves) * 2


def window_twins(v):
    W = (2 * 3 ** (v + 1) - 1) ** 2
    return [y for y in range(3 ** v, (W - 1) // 6 + 1, 3 ** v) if 6 * y + 1 < W and sp.isprime(6 * y - 1) and sp.isprime(6 * y + 1)]


def main():
    mode = sys.argv[1]
    if mode == 'gens':
        v, p = int(sys.argv[2]), int(sys.argv[3])
        t0 = time.time(); r0, gl = gens(v, p)
        say('# Session 159: generators of P (theta = %d mod %d) at v = %d from the coset search of at most six signed cosines (session159a.py gens %d %d)' % (r0, p, v, v, p))
        say('generators found: %d; time %.0f s' % (len(gl), time.time() - t0))
        say('| Z (pi = 1 - Z) | N(pi) | T2(pi) |'); say('|---|---|---|')
        for terms, n1, t2 in sorted(gl, key=lambda g: g[2]):
            say('| %s | %d | %.2f |' % (' '.join('%+d c_%d' % (t, k) for k, t in terms), n1, t2))
        with open(os.path.join(HERE, 'session159a_gens_v%d_%d.txt' % (v, p)), 'w', encoding='utf-8') as f:
            f.write('\n'.join(OUT) + '\n')
    elif mode == 'steer':
        v, p = int(sys.argv[2]), int(sys.argv[3]); R = int(sys.argv[4]) if len(sys.argv) > 4 else 20
        gl = []
        for line in open(os.path.join(HERE, 'session159a_gens_v%d_%d.txt' % (v, p)), encoding='utf-8'):
            if line.startswith('| +') or line.startswith('| -'):
                parts = line.split('|'); toks = parts[1].split()
                gl.append(([(int(toks[i + 1][2:]), int(toks[i])) for i in range(0, len(toks), 2)], int(parts[2]), float(parts[3])))
        say('# Session 159: unit steering at v = %d for (%d, %d) (session159a.py steer %d %d %d)' % (v, p, p + 2, v, p, R))
        say('generators: %d; targets: the constant log(p)/n and %d perturbations (normal, sd 0.5, seed 159)' % (len(gl), R))
        t0 = time.time(); stats, windows, nc = steer(v, p, gl, R)
        say('candidates per (generator, target): %d (moves of at most two reduced steps, both signs); time %.0f s' % (nc, time.time() - t0)); say()
        say('| generator | target | sum |Babai coefficients| | congruent candidates | min |k| among them (N(2 - x) = +-(p+2)k), target, sign |'); say('|---|---|---|---|---|')
        for gi, ti, kk, ncg, best in stats:
            say('| %d | %d | %d | %d | %s |' % (gi, ti, kk, ncg, '-' if best is None else '%.4g (t %d, e %d)' % best))
        say(); say('## Window candidates checked exactly')
        say('| generator | target | sign | move | N(x) | N(2 - x) | x (basis 1, c_1 ..) | T2(x) |'); say('|---|---|---|---|---|---|---|---|')
        for w in windows:
            say('| %d | %d | %d | %s | %d | %d | %s | %.2f |' % w)
        with open(os.path.join(HERE, 'session159a_steer_v%d_%d.txt' % (v, p)), 'w', encoding='utf-8') as f:
            f.write('\n'.join(OUT) + '\n')
    elif mode == 'gate3':
        R = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        say('# Session 159: gate at v = 3, every window twin of level >= 3 (session159a.py gate3 %d)' % R); say()
        say('| y | pair | generators of P | congruent candidates | min |k| | window points (exact, D = 2) | first window x (basis 1, c_1 ..) |'); say('|---|---|---|---|---|---|---|')
        for y in window_twins(3):
            p = 6 * y - 1
            r0, gl = gens(3, p)
            if not gl:
                say('| %d | %d, %d | 0 | - | - | - | - |' % (y, p, p + 2)); continue
            stats, windows, nc = steer(3, p, gl, R, quiet=True)
            ncg = sum(s[3] for s in stats); bk = min((s[4][0] for s in stats if s[4]), default=None)
            good = [w for w in windows if w[4] + w[5] == 2 and abs(w[4]) == p and abs(w[5]) == p + 2]
            say('| %d | %d, %d | %d | %d | %s | %d | %s |' % (y, p, p + 2, len(gl), ncg, '-' if bk is None else '%.4g' % bk, len(good), good[0][6] if good else '-'))
        with open(os.path.join(HERE, 'session159a_gate3.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
