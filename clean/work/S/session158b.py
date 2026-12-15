# Session 158, line S: window points of A_v among signed sums of at most six cosines on the full index set
# (c_k = zeta^k + zeta^-k, c_0 = 2, k = 0..(N-1)/2, N = 3^(v+1)), for one twin pair (p, p + 2), by the coset condition of
# S157: Z = 1 mod P (P above p, fixed root r) and Z = -1 mod Q (Q above p + 2, every root s). Each form is split into two
# halves of 1..3 signed terms; the halves are matched by the congruence mod p (p + 2) (meet in the middle), so the
# family "at most six distinct indices, coefficients +-1" is covered completely for the pair.
# Usage: session158b.py v p [maxhalf]
import os, sys, math, itertools, time
import numpy as np
import flint
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def roots_theta(v, p):
    x = np.arange(p, dtype=np.int64)
    t = x.copy()
    for _ in range(v):
        t = (t * t % p * t - 3 * t) % p
    return [int(r) for r in np.where((t + 1) % p == 0)[0]]


def cvals(r, p, H):
    c = [2 % p, r % p]
    for k in range(2, H + 1):
        c.append((r * c[-1] - c[-2]) % p)
    return np.array(c[:H + 1], dtype=np.int64)


def halves(H, maxhalf):
    idx, sg = [], []
    for m in range(1, maxhalf + 1):
        combs = np.array(list(itertools.combinations(range(H + 1), m)), dtype=np.int16)
        for signs in itertools.product((1, -1), repeat=m):
            idx.append(np.hstack([combs, np.full((len(combs), 3 - m), -1, dtype=np.int16)]))
            sg.append(np.tile(np.array(list(signs) + [0] * (3 - m), dtype=np.int8), (len(combs), 1)))
    return np.vstack(idx), np.vstack(sg)


def half_values(idx, sg, cv, mod):
    val = np.zeros(len(idx), dtype=np.int64)
    for t in range(3):
        k = idx[:, t]; s = sg[:, t].astype(np.int64)
        val = (val + s * cv[np.where(k >= 0, k, 0)]) % mod
    return val


class Exact:
    def __init__(self, v):
        self.N = 3 ** (v + 1); n = 3 ** v
        c = [0] * (2 * n + 1); c[0] = 1; c[n] = 1; c[2 * n] = 1
        self.phi = flint.fmpz_poly(c)
        H = (self.N - 1) // 2
        self.J = np.array([J for J in range(1, H + 1) if J % 3])
        self.C = np.array([[2 * math.cos(2 * math.pi * k * J / self.N) for J in self.J] for k in range(H + 1)])

    def norm(self, const, terms):
        co = [0] * self.N; co[0] = const
        e = np.full(len(self.J), float(const))
        for k, s in terms:
            if k == 0:
                co[0] += 2 * s
            else:
                co[k] += s; co[self.N - k] += s
            e = e + s * self.C[k]
        r = int(self.phi.resultant(flint.fmpz_poly(co) % self.phi))
        m = math.isqrt(abs(r)); assert m * m == abs(r)
        return int(np.sign(np.prod(np.sign(e)))) * m


def main():
    v, p = int(sys.argv[1]), int(sys.argv[2]); maxhalf = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 3
    pp = p + 2; N = 3 ** (v + 1); H = (N - 1) // 2; M = p * pp
    say('# Session 158: forms of at most %d signed cosines (c_0 = 2, indices 0..%d) for the pair (%d, %d) at v = %d (session158b.py %s)' % (
        2 * maxhalf, H, p, pp, v, ' '.join(sys.argv[1:])))
    rP = roots_theta(v, p); rQ = roots_theta(v, pp)
    say('roots of T^%d(x) + 1: %d mod %d, %d mod %d. P: theta = %d mod %d (one Galois orbit); Q: every root.' % (v, len(rP), p, len(rQ), pp, rP[0], p))
    idx, sg = halves(H, maxhalf)
    say('halves (1..%d signed terms): %d' % (maxhalf, len(idx)))
    E = Exact(v)
    Cf = E.C
    # embeddings are formed only for matched pairs (memory)
    cvP = cvals(rP[0], p, H); aP = half_values(idx, sg, cvP, p)
    inv = pow(p, -1, pp)
    tgt_P, tgt_Q = 1 % p, (-1) % pp
    seen = set(); rows = []; stats = []; t0 = time.time()
    lp, lq = math.log(p), math.log(pp)
    for s in rQ:
        cvQ = cvals(s, pp, H); aQ = half_values(idx, sg, cvQ, pp)
        val = (aP + p * (((aQ - aP) % pp) * inv % pp)) % M          # CRT
        T = (tgt_P + p * (((tgt_Q - tgt_P) % pp) * inv % pp)) % M
        order = np.argsort(val, kind='stable'); sv = val[order]
        need = (T - val) % M
        lo = np.searchsorted(sv, need, 'left'); hi = np.searchsorted(sv, need, 'right')
        b_idx = order[np.concatenate([np.arange(l, h) for l, h in zip(lo[hi > lo], hi[hi > lo])])] if (hi > lo).any() else np.array([], dtype=np.int64)
        a_idx = np.repeat(np.arange(len(val))[hi > lo], (hi - lo)[hi > lo])
        keep = a_idx < b_idx
        a_idx, b_idx = a_idx[keep], b_idx[keep]
        # disjoint index sets
        IA = idx[a_idx].astype(np.int32); IB = idx[b_idx].astype(np.int32)
        clash = np.zeros(len(a_idx), dtype=bool)
        for u in range(3):
            for w in range(3):
                clash |= (IA[:, u] >= 0) & (IA[:, u] == IB[:, w])
        a_idx, b_idx = a_idx[~clash], b_idx[~clash]
        # embeddings and float norms, in chunks
        nw = 0; best = None
        for c0 in range(0, len(a_idx), 200000):
            A = a_idx[c0:c0 + 200000]; B = b_idx[c0:c0 + 200000]
            Z = np.zeros((len(A), len(E.J)))
            for X in (A, B):
                for u in range(3):
                    k = idx[X, u]; sgn = sg[X, u].astype(float)
                    Z += sgn[:, None] * Cf[np.where(k >= 0, k, 0)]
            l1 = np.sum(np.log(np.abs(1 - Z) + 1e-300), axis=1); l2 = np.sum(np.log(np.abs(1 + Z) + 1e-300), axis=1)
            gap = (l1 - lp) + (l2 - lq)
            j = int(np.argmin(gap)) if len(gap) else -1
            if j >= 0 and (best is None or gap[j] < best[0]):
                best = (float(gap[j]), float(l1[j] - lp), float(l2[j] - lq))
            for j in np.where((np.abs(l1 - lp) < 1e-6) & (np.abs(l2 - lq) < 1e-6))[0]:
                terms = []
                for X in (A[j], B[j]):
                    for u in range(3):
                        if idx[X, u] >= 0:
                            terms.append((int(idx[X, u]), int(sg[X, u])))
                key = tuple(sorted(terms))
                if key in seen:
                    continue
                seen.add(key)
                n1 = E.norm(1, [(k, -t) for k, t in terms]); n2 = E.norm(1, terms)
                rows.append((s, key, n1, n2)); nw += 1
        stats.append((s, len(a_idx), nw, best))
    say('time %.0f s' % (time.time() - t0)); say()
    say('| Q: theta = s mod %d | matched pairs of halves (disjoint) | window points | min over the matches of log(|N(1-Z)|/p) + log(|N(1+Z)|/(p+2)) (its two parts) |' % pp)
    say('|---|---|---|---|')
    for s, nm, nw, best in stats:
        say('| %d | %d | %d | %s |' % (s, nm, nw, '-' if best is None else '%.3f (%.3f, %.3f)' % best))
    say()
    elems = {}
    for s, key, n1, n2 in rows:
        e = np.zeros(len(E.J))
        for k, t in key:
            e = e + t * E.C[k]
        ek = tuple(np.round(e, 6))
        elems.setdefault(ek, []).append(len(key))
    say('Distinct elements among the window points: %d (the full index set has the relations c_k + c_(N/3-k) + c_(N/3+k) = 0 for 3 not dividing k, so one element has several short forms); fewest terms per element: %s' % (
        len(elems), sorted(min(t) for t in elems.values())))
    say()
    say('## Window points found (exact norms over K_%d)' % v)
    say('| Q root | Z = sum eps c_k (k: eps) | terms | N(1 - Z) | N(1 + Z) | D |'); say('|---|---|---|---|---|---|')
    for s, key, n1, n2 in rows:
        say('| %d | %s | %d | %d | %d | %d |' % (s, ' '.join('%+d c_%d' % (t, k) for k, t in key), len(key), n1, n2, n1 + n2))
    if 'nowrite' in sys.argv:
        return
    with open(os.path.join(HERE, 'session158b_v%d_%d_h%d.txt' % (v, p, maxhalf)), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
