# Session 160, line S: beam descent on the cancellation sum f = Sum_J log|2 - x_J|, x = eps * pi, over the LLL-reduced
# cyclotomic units (moves +-e_b, both signs of x), with the congruence x = 2 mod Q tested at every root for every state
# expanded; congruent states with |N(2 - x)| = p + 2 are checked by exact norms (degree n resultant).
# Usage: session160a.py v p [W] [T]   (generators: the S159 coset search; for v = 4 read from session159a_gens_v4_<p>.txt)
import os, sys, math, time
import numpy as np
import flint
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session158b import roots_theta, cvals
from session159a import Field, gens, unit_mod

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def setup(F, p):
    n = F.n; pp = p + 2; order = pp - 1
    g = sp.primitive_root(pp); dl = np.zeros(pp, dtype=np.int64); t = 1
    for e in range(order):
        dl[t] = e; t = t * g % pp
    rQ = roots_theta(F.v, pp); cvQ = [cvals(s, pp, F.H) for s in rQ]
    dlu = np.array([[dl[unit_mod(F, a, cv, pp)] for cv in cvQ] for a in F.A], dtype=np.int64)
    Mi = flint.fmpz_mat([[int(round(t * 2 ** 30)) for t in row] for row in F.ulog])
    red, Tm = Mi.lll(transform=True)
    U = np.array([[int(Tm[i, j]) for j in range(n - 1)] for i in range(n - 1)], dtype=object)
    Rb = np.array(U.astype(float) @ F.ulog)
    Rsg = np.array((U @ F.uneg.astype(object)) % 2, dtype=np.int64)
    Wd = np.array((U @ dlu.astype(object)) % order, dtype=np.int64)
    Bs = np.zeros_like(Rb)
    for i in range(n - 1):
        w = Rb[i].copy()
        for j in range(i):
            w -= (Rb[i] @ Bs[j] / (Bs[j] @ Bs[j])) * Bs[j]
        Bs[i] = w
    return dict(dl=dl, cvQ=cvQ, dl2=int(dl[2]), order=order, Rb=Rb, Rsg=Rsg, Wd=Wd, Bs=Bs, bb=np.array([b @ b for b in Bs]), U=U)


def babai(S, w):
    Rb, Bs, bb = S['Rb'], S['Bs'], S['bb']; k = np.zeros(len(Rb)); r = w.copy()
    for i in range(len(Rb) - 1, -1, -1):
        k[i] = round(r @ Bs[i] / bb[i]); r = r - k[i] * Rb[i]
    return k.astype(np.int64)


def descend(F, S, p, gl, W, T):
    n = F.n; pp = p + 2; order = S['order']; half = order // 2; lq = math.log(pp)
    Rb, Rsg, Wd = S['Rb'], S['Rsg'], S['Wd']; m = n - 1
    moves = [(b, s) for b in range(m) for s in (1, -1)]
    mb = np.array([b for b, s in moves]); ms = np.array([s for b, s in moves])
    results = []; near = []; windows = []; tested = 0; ncong = 0
    for gi, (terms, npi, t2) in enumerate(gl):
        pi = 1 - sum(t * F.C[k] for k, t in terms)
        lpi = np.log(np.abs(pi)); spi = (pi < 0).astype(np.int64)
        dlpi = np.array([S['dl'][(1 - sum(t * int(cv[k]) for k, t in terms)) % pp] for cv in S['cvQ']], dtype=np.int64)
        starts = [np.zeros(m, dtype=np.int64), babai(S, np.full(n, math.log(p) / n) - lpi)]
        K = np.array(starts); visited = set(k.tobytes() for k in K)
        best_f = math.inf; best_cong = (math.inf, None)
        for step in range(T + 1):
            if step == 0:
                Kc = K
            else:
                Kc = np.repeat(K, len(moves), axis=0)
                Kc[np.arange(len(Kc)), np.tile(mb, len(K))] += np.tile(ms, len(K))
                keys = [k.tobytes() for k in Kc]
                keep = []; seen = set()
                for i, kk in enumerate(keys):
                    if kk not in visited and kk not in seen:
                        seen.add(kk); keep.append(i)
                Kc = Kc[keep]
            if len(Kc) == 0:
                break
            logx = lpi + Kc @ Rb
            neg = (spi + Kc @ Rsg) % 2
            dlx = (dlpi[None, :] + (Kc @ Wd) % order) % order
            fs = np.full(len(Kc), np.inf)
            for e in (0, 1):
                x = np.where((neg + e) % 2 == 1, -1.0, 1.0) * np.exp(logx)
                f = np.sum(np.log(np.abs(2 - x)), axis=1)
                fs = np.minimum(fs, f)
                cong = np.any((dlx + e * half) % order == S['dl2'], axis=1)
                tested += len(Kc); ncong += int(cong.sum())
                for i in np.where(cong)[0]:
                    kk = math.exp(f[i] - lq)
                    if kk < best_cong[0]:
                        best_cong = (kk, (Kc[i].copy(), e, step))
                    if abs(kk - 1) < 1e-3:
                        a = np.linalg.solve(F.Eb, x[i]); ar = np.round(a).astype(np.int64)
                        if np.max(np.abs(a - ar)) < 1e-4:
                            n1 = F.norm_coords(ar); b2 = -ar.copy(); b2[0] += 2; n2 = F.norm_coords(b2)
                            windows.append((gi, step, e, n1, n2, [int(t) for t in ar]))
            best_f = min(best_f, float(fs.min()))
            for k in Kc:
                visited.add(k.tobytes())
            order_f = np.argsort(fs)[:W]
            K = Kc[order_f]
        results.append((gi, best_f, best_cong[0], best_cong[1]))
        if best_cong[1] is not None:
            near.append((best_cong[0], gi, best_cong[1], lpi, spi))
    return results, near, windows, tested, ncong


def exact_cofactor(F, near, p):
    out = []
    for kk, gi, (kv, e, step), lpi, spi in sorted(near, key=lambda t: t[0])[:3]:
        logx = lpi + kv @ SG['Rb']; neg = (spi + kv @ SG['Rsg']) % 2
        x = np.where((neg + e) % 2 == 1, -1.0, 1.0) * np.exp(logx)
        a = np.linalg.solve(F.Eb, x); ar = np.round(a).astype(np.int64)
        if np.max(np.abs(a - ar)) > 1e-4:
            out.append((gi, step, kk, None, None, None)); continue
        n1 = F.norm_coords(ar); b2 = -ar.copy(); b2[0] += 2; n2 = F.norm_coords(b2)
        k = n2 // (p + 2) if n2 % (p + 2) == 0 else None
        out.append((gi, step, kk, n1, n2, None if k is None else (k, sp.factorint(k))))
    return out


SG = {}


def main():
    v, p = int(sys.argv[1]), int(sys.argv[2])
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 64; T = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    F = Field(v)
    say('# Session 160: beam descent on f = Sum log|2 - eps pi_J| at v = %d for (%d, %d), beam W = %d, steps T = %d (session160a.py %s)' % (
        v, p, p + 2, W, T, ' '.join(sys.argv[1:])))
    t0 = time.time()
    fn = os.path.join(HERE, 'session159a_gens_v%d_%d.txt' % (v, p))
    if v == 4 and os.path.exists(fn):
        gl = []
        for line in open(fn, encoding='utf-8'):
            if line.startswith('| +') or line.startswith('| -'):
                parts = line.split('|'); toks = parts[1].split()
                gl.append(([(int(toks[i + 1][2:]), int(toks[i])) for i in range(0, len(toks), 2)], int(parts[2]), float(parts[3])))
    else:
        r0, gl = gens(v, p)
    say('generators of P: %d (coset search of S159); starts per generator: eps = 1 and the Babai point toward log(p)/n' % len(gl))
    S = setup(F, p); SG.update(S)
    results, near, windows, tested, ncong = descend(F, S, p, gl, W, T)
    say('states tested (with both signs): %d; congruent: %d; time %.0f s' % (tested, ncong, time.time() - t0)); say()
    say('| generator | min f reached (log|N(2 - x)|) | min cofactor estimate among congruent states | at step |')
    say('|---|---|---|---|')
    for gi, bf, bk, info in results:
        say('| %d | %.3f | %s | %s |' % (gi, bf, '%.4g' % bk if info else '-', info[2] if info else '-'))
    say()
    say('## Window points (exact norms; D = N(x) + N(2 - x))')
    say('| generator | step | sign | N(x) | N(2 - x) | D | x (basis 1, c_1 ..) |'); say('|---|---|---|---|---|---|---|')
    seen = set()
    for gi, step, e, n1, n2, ar in windows:
        if tuple(ar) in seen:
            continue
        seen.add(tuple(ar))
        say('| %d | %d | %d | %d | %d | %d | %s |' % (gi, step, e, n1, n2, n1 + n2, ar))
    say('distinct window elements with D = 2: %d' % len({tuple(w[5]) for w in windows if w[3] + w[4] == 2}))
    say()
    say('## The three smallest congruent cofactors, exact (N(2 - x) = (p + 2) k)')
    say('| generator | step | estimate | N(x) | N(2 - x) | k and its factorization |'); say('|---|---|---|---|---|---|')
    for gi, step, kk, n1, n2, kf in exact_cofactor(F, near, p):
        say('| %d | %d | %.4g | %s | %s | %s |' % (gi, step, kk, n1, n2, kf))
    with open(os.path.join(HERE, 'session160a_v%d_%d.txt' % (v, p)), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
