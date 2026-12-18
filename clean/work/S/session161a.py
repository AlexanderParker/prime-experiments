# Session 161, line S: the relative-norm image one level down of the window points on file, read against the points of
# the lower level (level 2 -> 1 and level 3 -> 2). Exact arithmetic on the points on file only; no search.
# Elements are carried by their embeddings at 60 digits; every coordinate is rounded and its rounding error printed.
# Usage: session161a.py   (writes session161a_out.txt)
import os, sys, re
import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from session158b import roots_theta, cvals

mp.mp.dps = 60
OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def fac(N):
    N = abs(int(N))
    if N < 2:
        return str(N)
    return ' * '.join('%d^%d' % (q, e) if e > 1 else str(q) for q, e in sorted(sp.factorint(N).items()))


class Lev:
    """K_v = Q(theta_v); embeddings j = 1 .. (N - 1)/2, 3 not dividing j; basis 1, c_1 .. c_(n-1)."""

    def __init__(self, v):
        self.v = v; self.N = 3 ** (v + 1); self.n = 3 ** v
        self.J = [j for j in range(1, (self.N - 1) // 2 + 1) if j % 3]
        self.pos = {j: i for i, j in enumerate(self.J)}
        self.C = [[2 * mp.cos(2 * mp.pi * j * m / self.N) for m in range(self.N)] for j in self.J]
        n = self.n
        E = mp.matrix(n, n)
        for i in range(n):
            for k in range(n):
                E[i, k] = 1 if k == 0 else self.C[i][k]
        self.Einv = E ** -1
        self.ucs = [c for c in range(2, (self.N - 1) // 2 + 1) if c % 3]
        U = mp.matrix(n, len(self.ucs))
        for i, j in enumerate(self.J):
            for b, c in enumerate(self.ucs):
                U[i, b] = mp.log(abs(mp.sin(2 * mp.pi * c * j / self.N) / mp.sin(2 * mp.pi * j / self.N)))
        self.U = U
        self.UtUinvUt = (U.T * U) ** -1 * U.T

    def fold(self, m):
        m %= self.N
        return min(m, self.N - m)

    def emb_basis(self, x):
        return [x[0] + mp.fsum(x[k] * self.C[i][k] for k in range(1, self.n) if x[k]) for i in range(self.n)]

    def emb_full(self, terms):
        return [mp.fsum(c * (2 if k % self.N == 0 else self.C[i][k % self.N]) for k, c in terms.items())
                for i in range(self.n)]

    def coords(self, w):
        y = self.Einv * mp.matrix(w)
        r = [int(mp.nint(y[k])) for k in range(self.n)]
        return r, max(abs(y[k] - r[k]) for k in range(self.n))

    def norm(self, w):
        return int(mp.nint(mp.fprod(w)))

    def galois(self, w, s):
        return [w[self.pos[self.fold(s * j)]] for j in self.J]

    def unit_exps(self, w):
        """w a unit (embeddings): exponents e_c on eta_c = s_c / s_1 and the sign, with the reconstruction error."""
        l = mp.matrix([mp.log(abs(a)) for a in w])
        e = self.UtUinvUt * l
        ei = [int(mp.nint(e[b])) for b in range(len(self.ucs))]
        rec = []
        for i, j in enumerate(self.J):
            prod = mp.mpf(1)
            for b, c in enumerate(self.ucs):
                if ei[b]:
                    prod *= (mp.sin(2 * mp.pi * c * j / self.N) / mp.sin(2 * mp.pi * j / self.N)) ** ei[b]
            rec.append(w[i] / prod)
        sg = 1 if rec[0] > 0 else -1
        err = max(abs(r - sg) for r in rec)
        return sg, ei, err


def rel_norm(Up, Lo, w):
    """relative norm from K_v (embeddings w over Up.J) to K_(v-1) (embeddings over Lo.J)."""
    out = []
    for t in Lo.J:
        out.append(mp.fprod(w[Up.pos[j]] for j in Up.J if Lo.fold(j) == t))
    return out


class Primes:
    """index t of a prime above p in K_v: x in P_t iff (tau_t x)(r_0) = 0 mod p, r_0 the least root."""

    def __init__(self, L, p, r0=None):
        self.L = L; self.p = p
        if r0 is None:
            rs = roots_theta(L.v, p)
            assert len(rs) == L.n, (L.v, p, len(rs))
            r0 = min(rs)
        self.r0 = r0
        self.cv = [int(a) for a in cvals(r0, p, L.N // 2)]

    def index(self, x):
        L, p, cv = self.L, self.p, self.cv
        hits = [t for t in L.J if (x[0] + sum(x[k] * cv[L.fold(k * t)] for k in range(1, L.n))) % p == 0]
        assert len(hits) == 1, hits
        return hits[0]


def cls(L, tP, tQ):
    return L.fold(tQ * pow(tP, -1, L.N))


def sides(L, w_minus, w_plus, p):
    """(p-side, q-side) embeddings and coordinates of a pair (1 - Z, 1 + Z) or (a, b)."""
    xm, em = L.coords(w_minus); xp, ep = L.coords(w_plus)
    nm = L.norm(w_minus)
    if abs(nm) == p:
        return (w_minus, xm), (w_plus, xp), max(em, ep), 'a'
    return (w_plus, xp), (w_minus, xm), max(em, ep), 'b'


def image(Up, Lo, Zemb):
    one = [mp.mpf(1)] * Up.n
    a = rel_norm(Up, Lo, [1 - z for z in Zemb]); b = rel_norm(Up, Lo, [1 + z for z in Zemb])
    sg = [(u + w) / 2 for u, w in zip(a, b)]; dl = [(w - u) / 2 for u, w in zip(a, b)]
    xs, es = Lo.coords(sg); xd, ed = Lo.coords(dl)
    return a, b, xs, xd, max(es, ed)


def unit_pair(Lo, img_side, low_side, s):
    """eps = (image side) / tau_s(lower side)."""
    g = Lo.galois(low_side, s)
    w = [u / v for u, v in zip(img_side, g)]
    return Lo.unit_exps(w)


def ufmt(r):
    sg, ei, err = r
    return '%s(%s)' % ('+' if sg > 0 else '-', ','.join(map(str, ei)))


# ------------------------------------------------------------------ data on file
def load_pts2():
    rows = []
    with open(os.path.join(HERE, 'session152a_pts2.txt'), encoding='utf-8') as f:
        for line in f:
            a = [int(u) for u in line.split()]
            rows.append((a[0], a[1], a[2:]))
    return rows


def load_v3():
    """(column, source, kind, data): kind 'basis' (Z coords, basis 1, c_1 ..) or 'full' (terms dict, c_0 = 2)."""
    out = []
    files = [(675, 4049, ''), (1188, 7127, ''), (1755, 10529, ''), (1620, 9719, ''), (2322, 13931, ''),
             (2727, 16361, '_W256'), (2943, 17657, ''), (3483, 20897, ''), (3510, 21059, '')]
    pat = re.compile(r'^\| (\d+) \| (\d+) \| (\d) \| (-?\d+) \| (-?\d+) \| 2 \| \[([-\d, ]+)\] \|')
    for col, p, suf in files:
        seen = set()
        with open(os.path.join(HERE, 'session160a_v3_%d%s.txt' % (p, suf)), encoding='utf-8') as f:
            for line in f:
                m = pat.match(line)
                if not m:
                    continue
                x = tuple(int(u) for u in m.group(6).split(','))
                if x in seen:
                    continue
                seen.add(x)
                Z = [1 - x[0]] + [-u for u in x[1:]]
                out.append((col, 'S160 g%s s%s' % (m.group(1), m.group(2)), 'basis', Z))
    with open(os.path.join(HERE, 'session158c_out.txt'), encoding='utf-8') as f:
        for line in f:
            if not line.startswith('| 3 |'):
                continue
            parts = [u.strip() for u in line.strip().strip('|').split('|')]
            if ':' not in parts[5]:
                continue
            col = int(parts[1]); form = parts[5].split(':', 1)[1].split()
            terms = {}
            for i in range(0, len(form), 2):
                terms[int(form[i + 1][2:])] = int(form[i])
            out.append((col, 'S158 form', 'full', terms))
    for col, fn in ((135, 'session157a_pair_v3_809_811_B300.txt'), (270, 'session157a_pair_v3_1619_1621_B300.txt')):
        with open(os.path.join(HERE, fn), encoding='utf-8') as f:
            for line in f:
                m = re.match(r'^\| Q: .*\| ([\d.]+) \| \[([-\d, ]+)\] \| (-?\d+) \| (-?\d+) \|', line)
                if m:
                    out.append((col, 'S157 point', 'basis', [int(u) for u in m.group(2).split(',')]))
    return out


def main():
    L1, L2, L3 = Lev(1), Lev(2), Lev(3)
    say('# Session 161: the relative-norm image one level down (session161a.py)'); say()
    say('Embeddings at 60 digits; every coordinate rounded, the largest rounding error is printed per part. '
        'Basis of K_v: 1, c_1 .. c_(n-1), c_k = 2 cos(2 pi k / 3^(v+1)). Units: eta_c = s_c / s_1 in the order '
        'c = %s (level 1) and %s (level 2), written sign(e_c ..).' % (L1.ucs, L2.ucs)); say()

    # ---------------- level 3 -> 2: the gate
    say('## 1. Level 3 -> 2: images of the level-3 window points on file'); say()
    v3 = load_v3()
    say('| # | column | source | N_3(1 - Z), N_3(1 + Z) | N_2(a), N_2(b) | sigma (basis of K_2) | N_2(sigma) | N_2(delta) | sigma = 1 mod 3 | unit sigma |')
    say('|---|---|---|---|---|---|---|---|---|---|')
    imgs3 = []; maxerr = 0; distinct = {}; distinct_main = set()
    for idx, (col, src, kind, data) in enumerate(v3):
        Ze = L3.emb_basis(data) if kind == 'basis' else L3.emb_full(data)
        n1 = L3.norm([1 - z for z in Ze]); n2 = L3.norm([1 + z for z in Ze])
        a, b, xs, xd, err = image(L3, L2, Ze)
        maxerr = max(maxerr, err)
        na, nb = L2.norm(a), L2.norm(b)
        Ns, Nd = L2.norm(L2.emb_basis(xs)), L2.norm(L2.emb_basis(xd))
        m3 = xs[0] % 3 == 1 and all(u % 3 == 0 for u in xs[1:])
        key = (tuple(xs), tuple(xd))
        distinct.setdefault(key, []).append(idx)
        if src != 'S157 point':
            distinct_main.add(key)
        imgs3.append(dict(col=col, src=src, Ze=Ze, a=a, b=b, xs=xs, xd=xd, p=min(abs(n1), abs(n2))))
        say('| %d | %d | %s | %d, %d | %d, %d | %s | %s%s | %s%s | %s | %s |' % (
            idx, col, src, n1, n2, na, nb, xs, '-' if Ns < 0 else '', fac(Ns), '-' if Nd < 0 else '', fac(Nd),
            m3, abs(Ns) == 1))
    say(); say('Elements: %d; distinct images (sigma, delta): %d; without the two S157 points: %d. Largest rounding '
               'error: %.1e.' % (len(v3), len(distinct), len(distinct_main), float(maxerr)))
    say()

    # ---------------- level 2 rows: gate
    say('## 2. Level 2 -> 1: all 2698 rows of session152a_pts2.txt'); say()
    rows = load_pts2()
    by = {}
    maxerr = 0
    img2 = []
    for A, Bn, z in rows:
        Ze = L2.emb_basis(z)
        a, b, xs, xd, err = image(L2, L1, Ze)
        maxerr = max(maxerr, err)
        na, nb = L1.norm(a), L1.norm(b)
        Ns, Nd = L1.norm(L1.emb_basis(xs)), L1.norm(L1.emb_basis(xd))
        key = (min(abs(A), abs(Bn)), max(abs(A), abs(Bn)))
        d = by.setdefault(key, dict(rows=0, kept=0, m3=0, d3=0, unit=0, one=0, minN=None))
        d['rows'] += 1
        d['kept'] += (na == A and nb == Bn)
        d['m3'] += (xs[0] % 3 == 1 and all(u % 3 == 0 for u in xs[1:]))
        d['d3'] += (Nd % 3 == 0)
        d['unit'] += (abs(Ns) == 1)
        d['one'] += (xs == [1, 0, 0])
        if abs(Ns) > 1:
            d['minN'] = abs(Ns) if d['minN'] is None else min(d['minN'], abs(Ns))
        img2.append(dict(key=key, z=z, Ze=Ze, a=a, b=b, xs=xs, xd=xd, Ns=Ns, Nd=Nd))
    say('| members | twin | rows | members kept | sigma = 1 mod 3 | 3 \\| N_1(delta) | sigma a unit | sigma = 1 | least \\|N_1(sigma)\\| > 1 |')
    say('|---|---|---|---|---|---|---|---|---|')
    for key in sorted(by):
        d = by[key]
        tw = key[0] % 3 != 0 and key[1] % 3 != 0
        say('| %d, %d | %s | %d | %d | %d | %d | %d | %d | %s |' % (key[0], key[1], tw, d['rows'], d['kept'], d['m3'],
                                                                 d['d3'], d['unit'], d['one'], d['minN']))
    say(); say('Total rows %d; unit-sigma rows %d. Largest rounding error %.1e.' % (
        len(rows), sum(d['unit'] for d in by.values()), float(maxerr)))
    say()

    # ---------------- step 2 -> 1 at 107 and 269
    say('## 3. Step 2 -> 1: images of the level-2 rows of (107, 109) and (269, 271) against the A_1 points on file'); say()
    low1 = {107: [-28, 20, -12], 269: [-35, 25, -15]}
    for p, Z1 in low1.items():
        q = p + 2
        PP, PQ = Primes(L1, p), Primes(L1, q)
        Ze = L1.emb_basis(Z1)
        (lp, lpx), (lq, lqx), err, sd = sides(L1, [1 - z for z in Ze], [1 + z for z in Ze], p)
        tPl, tQl = PP.index(lpx), PQ.index(lqx)
        dl = cls(L1, tPl, tQl)
        say('### (%d, %d): lower point Z\' = %s; p-side %s (t_P = %d), q-side %s (t_Q = %d); class d = %d' % (
            p, q, Z1, lpx, tPl, lqx, tQl, dl))
        say()
        # level-2 own classes of the rows (read-out)
        P2, Q2 = Primes(L2, p), Primes(L2, q)
        own = {}
        groups = {}
        maxu = 0
        for r in img2:
            if r['key'] != (p, q):
                continue
            Zw = r['Ze']
            (up, upx), (uq, uqx), _, _ = sides(L2, [1 - z for z in Zw], [1 + z for z in Zw], p)
            d2 = cls(L2, P2.index(upx), Q2.index(uqx))
            own[d2] = own.get(d2, 0) + 1
            (ip, ipx), (iq, iqx), _, side = sides(L1, r['a'], r['b'], p)
            tP, tQ = PP.index(ipx), PQ.index(iqx)
            di = cls(L1, tP, tQ)
            s = tPl * pow(tP, -1, L1.N) % L1.N
            s2 = tQl * pow(tQ, -1, L1.N) % L1.N
            e1 = unit_pair(L1, ip, lp, s); e2 = unit_pair(L1, iq, lq, s2)
            maxu = max(maxu, e1[2], e2[2])
            g = groups.setdefault((tuple(r['xs']), tuple(r['xd']) if side == 'a' else tuple(-u for u in r['xd'])), [])
            g.append((di, L1.fold(s), L1.fold(s2), ufmt(e1), ufmt(e2), r['Ns'], r['Nd']))
        say('Classes of the level-2 rows themselves in K_2 (d in (Z/27)*/+-1): %s.' % dict(sorted(own.items())))
        say()
        hist = {}
        for k, g in groups.items():
            for row in g:
                hist[row[0]] = hist.get(row[0], 0) + 1
        say('Image classes in K_1 over the rows: %s; lower class %d. Distinct images (sigma, +-delta): %d. Largest unit '
            'reconstruction error %.1e.' % (dict(sorted(hist.items())), dl, len(groups), float(maxu)))
        say()
        say('| sigma (basis of K_1) | delta, p-side first | N_1(sigma) | N_1(delta) | rows | class d | match | tau (s) | tau\' (s\') | eps (p-side) | eps\' (q-side) |')
        say('|---|---|---|---|---|---|---|---|---|---|---|')
        for k in sorted(groups, key=lambda k: (abs(groups[k][0][5]), k)):
            g = groups[k]
            vals = sorted(set(row[:5] for row in g))
            for vrow in vals:
                cnt = sum(1 for row in g if row[:5] == vrow)
                say('| %s | %s | %d | %d | %d | %d | %s | %d | %d | %s | %s |' % (
                    list(k[0]), list(k[1]), g[0][5], g[0][6], cnt, vrow[0], vrow[0] == dl, vrow[1], vrow[2], vrow[3], vrow[4]))
        say()

    # ---------------- restriction of the class (compatible base roots r_(v-1) = T(r_v))
    say('## 3b. The class of the image is the class of the point, reduced (base roots r_(v-1) = T(r_v) mod p)'); say()
    say('| step | members | points | image index = point index mod 3^v, p-side | q-side | image class = point class mod 3^v |')
    say('|---|---|---|---|---|---|')

    def restrict_check(Up, Lo, p, items):
        q = p + 2
        PU, QU = Primes(Up, p), Primes(Up, q)
        PL = Primes(Lo, p, (PU.r0 ** 3 - 3 * PU.r0) % p); QL = Primes(Lo, q, (QU.r0 ** 3 - 3 * QU.r0) % q)
        okP = okQ = okD = 0
        for Ze, a, b in items:
            (up, upx), (uq, uqx), _, _ = sides(Up, [1 - z for z in Ze], [1 + z for z in Ze], p)
            (ip, ipx), (iq, iqx), _, _ = sides(Lo, a, b, p)
            tPu, tQu = PU.index(upx), QU.index(uqx)
            tPl, tQl = PL.index(ipx), QL.index(iqx)
            okP += Lo.fold(tPu) == tPl; okQ += Lo.fold(tQu) == tQl
            okD += Lo.fold(cls(Up, tPu, tQu)) == cls(Lo, tPl, tQl)
        return len(items), okP, okQ, okD

    for p in (107, 269):
        it = [(r['Ze'], r['a'], r['b']) for r in img2 if r['key'] == (p, p + 2)]
        say('| 2 -> 1 | %d, %d | %d | %d | %d | %d |' % ((p, p + 2) + restrict_check(L2, L1, p, it)))
    for col in sorted(set(im['col'] for im in imgs3)):
        p = 6 * col - 1
        it = [(im['Ze'], im['a'], im['b']) for im in imgs3 if im['col'] == col]
        say('| 3 -> 2 | %d, %d | %d | %d | %d | %d |' % ((p, p + 2) + restrict_check(L3, L2, p, it)))
    say()

    # ---------------- step 3 -> 2 at 135, 270, 378, 432
    say('## 4. Step 3 -> 2: images of the level-3 points of 135, 270, 378, 432 against the level-2 rows of the same pair'); say()
    for col in (135, 270, 378, 432):
        p = 6 * col - 1; q = p + 2
        P2, Q2 = Primes(L2, p), Primes(L2, q)
        lows = []
        for r in img2:
            if r['key'] != (p, q):
                continue
            Zw = r['Ze']
            (lp, lpx), (lq, lqx), _, _ = sides(L2, [1 - z for z in Zw], [1 + z for z in Zw], p)
            tP, tQ = P2.index(lpx), Q2.index(lqx)
            lows.append(dict(z=r['z'], lp=lp, lq=lq, tP=tP, tQ=tQ, d=cls(L2, tP, tQ)))
        hist = {}
        for lw in lows:
            hist[lw['d']] = hist.get(lw['d'], 0) + 1
        say('### column %d (%d, %d): %d level-2 rows; their classes in K_2: %s' % (col, p, q, len(lows), dict(sorted(hist.items()))))
        say()
        for im in imgs3:
            if im['col'] != col:
                continue
            (ip, ipx), (iq, iqx), _, side = sides(L2, im['a'], im['b'], p)
            tP, tQ = P2.index(ipx), Q2.index(iqx)
            di = cls(L2, tP, tQ)
            say('- image from %s: sigma = %s, N_2(sigma) = %s; class d = %d; lower rows with this class: %d' % (
                im['src'], im['xs'], fac(L2.norm(L2.emb_basis(im['xs']))), di, hist.get(di, 0)))
            say()
            say('| lower row Z\' (basis of K_2) | class | s = tau | s\' = tau\' | eps (p-side) | eps\' (q-side) |')
            say('|---|---|---|---|---|---|')
            maxu = 0
            for lw in lows:
                s = lw['tP'] * pow(tP, -1, L2.N) % L2.N
                s2 = lw['tQ'] * pow(tQ, -1, L2.N) % L2.N
                if lw['d'] != di:
                    continue
                e1 = unit_pair(L2, ip, lw['lp'], s); e2 = unit_pair(L2, iq, lw['lq'], s2)
                maxu = max(maxu, e1[2], e2[2])
                say('| %s | %d | %d | %d | %s | %s |' % (lw['z'], lw['d'], L2.fold(s), L2.fold(s2), ufmt(e1), ufmt(e2)))
            say(); say('Largest unit reconstruction error %.1e.' % float(maxu)); say()

    # ---------------- the ten columns beyond 53^2
    say('## 5. The ten columns with members beyond 53^2 = 2809: ideals of sigma and delta'); say()
    say('No A_2 point of these pairs is on file: session152a_pts2.txt holds members below 2809 only. A prime q of '
        'K_2 has residue degree 1 iff q = +-1 mod 27; f is given per prime.'); say()
    say('| column | source | N_2(sigma) with f per prime | N_2(delta) with f per prime |')
    say('|---|---|---|---|')

    def resdeg(q):
        if q == 3:
            return 'ram'
        k, f = q % 27, 1
        while k not in (1, 26):
            k = k * (q % 27) % 27; f += 1
        return 'f%d' % f

    def facf(N):
        N = abs(int(N))
        return ' * '.join(('%d^%d' % (q, e) if e > 1 else str(q)) + '[' + resdeg(q) + ']' for q, e in sorted(sp.factorint(N).items()))

    for im in imgs3:
        if im['col'] in (135, 270, 378, 432):
            continue
        Ns = L2.norm(L2.emb_basis(im['xs'])); Nd = L2.norm(L2.emb_basis(im['xd']))
        say('| %d | %s | %s%s | %s%s |' % (im['col'], im['src'], '-' if Ns < 0 else '', facf(Ns), '-' if Nd < 0 else '', facf(Nd)))
    say()
    with open(os.path.join(HERE, 'session161a_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
