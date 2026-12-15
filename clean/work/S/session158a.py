# Session 158, line S: the short form Z = c_i + c_j - c_k - c_l (full cosine index set of Q(zeta_N), N = 3^(v+1),
# c_k = zeta^k + zeta^-k, c_0 = 2) read in its own coordinate. Exact norms over K_v = Q(theta_v) from the resultant with
# Phi_N (N_Q(zeta)(a) = N_K(a)^2; sign from the embeddings).
# Modes: points (the gate points and their readings), scan4 v (every four-term form at level v, window points listed).
import os, sys, math, itertools
import numpy as np
import flint
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


class Lev:
    def __init__(self, v):
        self.v = v; self.n = 3 ** v; self.N = 3 ** (v + 1); self.H = (self.N - 1) // 2
        c = [0] * (2 * self.n + 1); c[0] = 1; c[self.n] = 1; c[2 * self.n] = 1
        self.phi = flint.fmpz_poly(c)
        self.J = np.array([J for J in range(1, self.H + 1) if J % 3])
        self.C = np.array([[2 * math.cos(2 * math.pi * k * J / self.N) for J in self.J] for k in range(self.H + 1)])

    def emb(self, a):
        """a: dict index -> coefficient on c_k; plus key 'one' for the constant 1"""
        e = np.full(len(self.J), float(a.get('one', 0)))
        for k, t in a.items():
            if k != 'one':
                e = e + t * self.C[k]
        return e

    def poly(self, a):
        co = [0] * self.N
        co[0] += a.get('one', 0)
        for k, t in a.items():
            if k == 'one':
                continue
            if k == 0:
                co[0] += 2 * t
            else:
                co[k] += t; co[self.N - k] += t
        return flint.fmpz_poly(co) % self.phi

    def norm(self, a):
        r = int(self.phi.resultant(self.poly(a)))
        m = math.isqrt(abs(r)); assert m * m == abs(r)
        s = np.sign(np.prod(np.sign(self.emb(a))))
        return int(s) * m


def plus(a, b, sb=1):
    c = dict(a)
    for k, t in b.items():
        c[k] = c.get(k, 0) + sb * t
    return {k: t for k, t in c.items() if t}


def fold(k, N):
    k %= N
    return min(k, N - k)


def galois_normal(L, idx_plus, idx_minus):
    best = None
    for m in range(1, L.N):
        if m % 3 == 0:
            continue
        P = tuple(sorted(fold(m * k, L.N) for k in idx_plus)); M = tuple(sorted(fold(m * k, L.N) for k in idx_minus))
        key = (P, M)
        if best is None or key < best[0]:
            best = (key, m)
    return best


def sine_pairings(L, P, M):
    """c_i + c_j - c_k - c_l = (c_i - c_k) + (c_j - c_l) or (c_i - c_l) + (c_j - c_k); c_x - c_y = s_((x+y)/2) s_((x-y)/2),
    using c_y = c_(N-y) for parity. Returns the sine index pairs (a, b), with sign, folded to 1..N-1 by s_(-a) = -s_a."""
    out = []
    i, j = P; k, l = M
    for (x1, y1), (x2, y2) in [((i, k), (j, l)), ((i, l), (j, k))]:
        terms = []
        for x, y in [(x1, y1), (x2, y2)]:
            yy = y if (x - y) % 2 == 0 else L.N - y
            a, b = (x + yy) // 2, (x - yy) // 2

            def fs(t):
                t %= L.N
                return (t, 1) if t <= L.H else (L.N - t, -1)
            (a, s1), (b, s2) = fs(a), fs(b)
            terms.append((s1 * s2, a, b))
        out.append(terms)
    return out


def digits3(k, v):
    d = []
    for _ in range(v + 1):
        d.append(k % 3); k //= 3
    return ''.join(str(t) for t in reversed(d))


def F(v):
    # the window bound F_v = 2 * 3^(v+1) - 1 (F_3 = 161, F_4 = 485 as in the brief); window: members below F_v^2
    return 2 * 3 ** (v + 1) - 1


def tower(L):
    """s^(v+1) = prod_(i<=v) (1 + theta_i) as embeddings at level v (theta_i = c_(3^(v-i)) in the index set of N)"""
    e = np.ones(len(L.J))
    for i in range(1, L.v + 1):
        e = e * (1 + L.C[3 ** (L.v - i)])
    return e


def read_point(L, P, M, out_rows):
    Z = {}
    for k in P:
        Z[k] = Z.get(k, 0) + 1
    for k in M:
        Z[k] = Z.get(k, 0) - 1
    Z = {k: t for k, t in Z.items() if t}
    one = {'one': 1}
    Nm = L.norm(plus(one, Z, -1)); Np = L.norm(plus(one, Z, 1)); NZ = L.norm(Z)
    ez = L.emb(Z)
    say('### v = %d, Z = c_%d + c_%d - c_%d - c_%d' % (L.v, P[0], P[1], M[0], M[1]))
    say('- members N(1 - Z) = %d = %s, N(1 + Z) = %d = %s; D = %d; y = %s' % (
        Nm, sp.factorint(Nm), Np, sp.factorint(Np), Nm + Np, (max(abs(Nm), abs(Np)) - 1) // 6))
    say('- N(Z) = %d = %s; v_3(N(Z)) = v_lambda(Z) = %d' % (NZ, sp.factorint(NZ) if NZ else 0, sp.multiplicity(3, NZ) if NZ else -1))
    gn = galois_normal(L, P, M)
    say('- Galois normal form (k -> mk): plus %s, minus %s (m = %d)' % (gn[0][0], gn[0][1], gn[1]))
    say('- 3-adic digits of the indices (%d digits): plus %s, minus %s' % (L.v + 1, [digits3(k, L.v) for k in P], [digits3(k, L.v) for k in M]))
    for terms in sine_pairings(L, P, M):
        say('- sine form: ' + ' + '.join('%s s_%d s_%d' % ('' if s > 0 else '-', a, b) for s, a, b in terms))
    T = tower(L)
    say('- T2(Z) = %.2f, T2(1 - Z) = %.2f, T2(1 + Z) = %.2f (n = %d)' % (ez @ ez, (1 - ez) @ (1 - ez), (1 + ez) @ (1 + ez), L.n))
    say('- |1 - Z| at the embeddings, sorted: %s' % ', '.join('%.3f' % t for t in sorted(abs(1 - ez))))
    say('- |1 + Z| at the embeddings, sorted: %s' % ', '.join('%.3f' % t for t in sorted(abs(1 + ez))))
    say('- Z / s^(v+1) at the embeddings, sorted: %s' % ', '.join('%.3f' % t for t in sorted(ez / T)))
    say()
    out_rows.append((L.v, P, M, Nm, Np))


def scan4(v):
    L = Lev(v); H = L.H; W = F(v) ** 2
    say('## Four-term scan at v = %d: every c_i + c_j - c_k - c_l, i <= j, k <= l, {i, j} and {k, l} disjoint, indices 0..%d' % (v, H))
    # pairs (i<=j): sum embeddings; log-norm test by float, then exact
    pairs = [(i, j) for i in range(H + 1) for j in range(i, H + 1)]
    S = np.array([L.C[i] + L.C[j] for i, j in pairs])
    found = []; tested = 0
    for a in range(len(pairs)):
        Zs = S[a][None, :] - S  # Z for every (k, l)
        lm = np.sum(np.log(np.abs(1 - Zs) + 1e-300), axis=1); lp = np.sum(np.log(np.abs(1 + Zs) + 1e-300), axis=1)
        ok = np.where((lm < math.log(W) + 1e-6) & (lp < math.log(W) + 1e-6))[0]
        tested += len(pairs)
        for b in ok:
            P, M = pairs[a], pairs[b]
            if set(P) & set(M):
                continue
            Z = {}
            for k in P:
                Z[k] = Z.get(k, 0) + 1
            for k in M:
                Z[k] = Z.get(k, 0) - 1
            Nm = L.norm(plus({'one': 1}, Z, -1)); Np = L.norm(plus({'one': 1}, Z, 1))
            if Nm + Np == 2 and sp.isprime(abs(Nm)) and sp.isprime(abs(Np)):
                y = (max(abs(Nm), abs(Np)) - 1) // 6
                found.append((P, M, Nm, Np, y, sp.multiplicity(3, y)))
    say('index pairs %d, forms tested %d; window points (D = 2, both members prime, members below F_v^2 = %d): %d' % (len(pairs), tested, W, len(found)))
    say('| plus | minus | N(1 - Z) | N(1 + Z) | y | v_3(y) |'); say('|---|---|---|---|---|---|')
    for f in found:
        say('| %s | %s | %d | %d | %d | %d |' % f)
    say()
    return found

def scanprod(v):
    L = Lev(v); H = L.H; W = F(v) ** 2
    say('## Product scan at v = %d: every Z = (c_i - c_j)(c_k + c_l) = s_a s_b c_c c_d, 0 <= i < j <= %d, 0 <= k <= l <= %d' % (v, H, H))
    dif = [(i, j) for i in range(H + 1) for j in range(i + 1, H + 1)]
    sm = [(k, l) for k in range(H + 1) for l in range(k, H + 1)]
    S1 = np.array([L.C[i] - L.C[j] for i, j in dif]); S2 = np.array([L.C[k] + L.C[l] for k, l in sm])
    found = {}; tested = 0
    for a in range(len(dif)):
        Zs = S1[a][None, :] * S2
        lm = np.sum(np.log(np.abs(1 - Zs) + 1e-300), axis=1); lp = np.sum(np.log(np.abs(1 + Zs) + 1e-300), axis=1)
        tested += len(sm)
        for b in np.where((lm < math.log(W) + 1e-6) & (lp < math.log(W) + 1e-6))[0]:
            e = tuple(np.round(Zs[b], 6))
            if e in found:
                continue
            Nm, Np = (round(math.exp(lm[b])), round(math.exp(lp[b])))
            if not (sp.isprime(Nm) and sp.isprime(Np)):
                continue
            # exact: expand the product into cosines, c_x c_y = c_(x+y) + c_(x-y) (indices folded)
            Z = {}
            for x, sx in ((dif[a][0], 1), (dif[a][1], -1)):
                for y in sm[b]:
                    for t in (x + y, x - y):
                        t = fold(t, L.N); Z[t] = Z.get(t, 0) + sx
            Z = {k: t for k, t in Z.items() if t}
            n1 = L.norm(plus({'one': 1}, Z, -1)); n2 = L.norm(plus({'one': 1}, Z, 1))
            if n1 + n2 == 2:
                y = (max(abs(n1), abs(n2)) - 1) // 6
                found[e] = (dif[a], sm[b], n1, n2, y, sp.multiplicity(3, y))
    say('forms tested %d; distinct window elements: %d' % (tested, len(found)))
    say('| (i, j) | (k, l) | N(1 - Z) | N(1 + Z) | y | v_3(y) |'); say('|---|---|---|---|---|---|')
    for f in sorted(found.values(), key=lambda f: f[4]):
        say('| %s | %s | %d | %d | %d | %d |' % f)
    cols = sorted({f[4] for f in found.values()})
    say(); say('window columns reached: %s' % cols); say()


def main():
    mode = sys.argv[1]
    if mode == 'points':
        say('# Session 158: the five short-form window points read in their own coordinate (session158a.py points)'); say()
        rows = []
        for v, P, M in [(1, (0, 1), (2, 4)), (2, (0, 1), (5, 6)), (3, (1, 2), (17, 39)), (3, (1, 7), (17, 25)), (3, (1, 9), (12, 38))]:
            read_point(Lev(v), P, M, rows)
    elif mode == 'scanprod':
        v = int(sys.argv[2])
        say('# Session 158: product scan (session158a.py scanprod %d)' % v); say()
        scanprod(v)
    else:
        v = int(sys.argv[2])
        say('# Session 158: four-term scan (session158a.py scan4 %d)' % v); say()
        scan4(v)
    with open(os.path.join(HERE, 'session158a_%s.txt' % '_'.join(sys.argv[1:])), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
