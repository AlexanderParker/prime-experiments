# Session 162, line S: the window base orbit. For a window point Z of A_v (members m1 = |N(1 - Z)|, m2 = |N(1 + Z)|),
# r1 the root of T^v(x) + 1 mod m1 at which 1 - Z vanishes and r2 the root mod m2 at which 1 + Z vanishes, the base
# X = r1 mod m1, X = -r2 mod m2 has m1 | T^v(X) + 1 and m2 | T^v(X) - 1 (the double tooth, K64/K108).
# Law LDF (pre-registered in session162.md): X / theta = Z + (1 - Z^2) mu with mu in O_v, and
#   T^v(X) + 1 = N(1 - Z) N(1 - (1 + Z) mu),   T^v(X) - 1 = -N(1 + Z) N(1 + (1 - Z) mu)
# (one element mu carries both cofactors; the right cofactor is the mirror Z -> -Z, mu -> -mu of the left one).
# Checked on every window point on file at v = 1, 2, 3, exactly (integers compared after rounding at 320 digits).
# Usage: session162a.py   (writes session162a_out.txt)
import os, sys, re
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from session158b import roots_theta, cvals
import session161a as s161
mp.mp.dps = 320

OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def Tv(x, v):
    for _ in range(v):
        x = x ** 3 - 3 * x
    return x


def root_of(L, coords, m):
    """the root r of T^v(x) + 1 mod m at which the element (basis 1, c_1 ..) vanishes."""
    hits = []
    for r in roots_theta(L.v, m):
        cv = cvals(r, m, L.n - 1)
        if (coords[0] + sum(int(coords[k]) * int(cv[k]) for k in range(1, L.n))) % m == 0:
            hits.append(r)
    assert len(hits) == 1, (m, hits)
    return hits[0]


def crt(a, m, b, n):
    return (a + m * ((b - a) * pow(m, -1, n) % n)) % (m * n)


def base_of(L, z):
    Ze = L.emb_basis(z)
    one_m = [1 - t for t in Ze]; one_p = [1 + t for t in Ze]
    n1, n2 = L.norm(one_m), L.norm(one_p)
    xm, _ = L.coords(one_m); xp, _ = L.coords(one_p)
    m1, m2 = abs(n1), abs(n2)
    r1 = root_of(L, xm, m1); r2 = root_of(L, xp, m2)
    X = crt(r1, m1, (-r2) % m2, m2)
    return Ze, n1, n2, m1, m2, r1, r2, X


def ldf(L, Ze, n1, n2, X):
    th = [L.C[i][1] for i in range(L.n)]
    mu = [(X / th[i] - Ze[i]) / (1 - Ze[i] ** 2) for i in range(L.n)]
    mc, err = L.coords(mu)
    mue = L.emb_basis(mc)
    left = [1 - (1 + Ze[i]) * mue[i] for i in range(L.n)]
    right = [1 + (1 - Ze[i]) * mue[i] for i in range(L.n)]
    NL, NR = L.norm(left), L.norm(right)
    t = Tv(X, L.v)
    ok1 = (t + 1) % (n1 if n1 else 1) == 0 and t + 1 == n1 * NL
    ok2 = t - 1 == -n2 * NR
    return mc, err, NL, NR, ok1, ok2


def galois_coords(L, z, s):
    Ze = L.emb_basis(z)
    return L.coords(L.galois(Ze, s))[0]


def main():
    L = {1: s161.Lev(1), 2: s161.Lev(2), 3: s161.Lev(3)}
    say('# Session 162: the window base orbit and the double-tooth factorization LDF (session162a.py)'); say()

    # ---------------- gate: the manager's instance
    say('## 1. Gate: Z = c_0 + c_1 - c_5 - c_6 at level 2 (c_0 = 2)'); say()
    L2 = L[2]
    z = L2.coords(L2.emb_full({0: 1, 1: 1, 5: -1, 6: -1}))[0]
    Ze, n1, n2, m1, m2, r1, r2, X = base_of(L2, z)
    say('- Z in basis 1, c_1 .. c_8: %s; N(1 - Z) = %d, N(1 + Z) = %d.' % (z, n1, n2))
    say('- 1 - Z vanishes at r = %d mod %d; 1 + Z at s = %d mod %d; X = %d, n = X / 6 mod %d = %d (X = 6n: %s).' % (
        r1, m1, r2, m2, X, m1 * m2, X * pow(6, -1, m1 * m2) % (m1 * m2), X % 6 == 0))
    bases = []
    for t in L2.J:
        zt = galois_coords(L2, z, t)
        _, _, _, _, _, _, _, Xt = base_of(L2, zt)
        bases.append(Xt * pow(6, -1, m1 * m2) % (m1 * m2))
    say('- The bases n of the class (the nine Galois conjugates of Z): %s.' % sorted(bases))
    chk = all((Tv(6 * b, 2) + 1) % m1 == 0 and (Tv(6 * b, 2) - 1) % m2 == 0 for b in bases)
    allb = [b for b in range(m1 * m2) if (Tv(6 * b, 2) + 1) % m1 == 0 and (Tv(6 * b, 2) - 1) % m2 == 0]
    say('- Every base of the class has %d | T^2(6n) + 1 and %d | T^2(6n) - 1: %s. Bases mod %d with both divisibilities: %d.' % (
        m1, m2, chk, m1 * m2, len(allb)))
    say()

    # ---------------- the points on file
    pts = {1: [], 2: [], 3: []}
    with open(os.path.join(HERE, 'session153a_v1.txt'), encoding='utf-8') as f:
        seen = set()
        for line in f:
            m = re.match(r'^\| (\d+), (\d+) \| (\d+) \| \[(-?\d+), (-?\d+), (-?\d+)\]', line)
            if m:
                zz = (int(m.group(4)), int(m.group(5)), int(m.group(6)))
                if zz not in seen:
                    seen.add(zz); pts[1].append(('y = %s' % m.group(3), list(zz)))
    for A, Bn, zz in s161.load_pts2():
        a, b = sorted((abs(A), abs(Bn)))
        if a % 3 and b % 3:
            pts[2].append(('%d, %d' % (a, b), zz))
    seen = set()
    for col, src, kind, data in s161.load_v3():
        zz = data if kind == 'basis' else L[3].coords(L[3].emb_full(data))[0]
        if tuple(zz) in seen:
            continue
        seen.add(tuple(zz)); pts[3].append(('column %d, %s' % (col, src), zz))

    say('## 2. LDF on every window point on file'); say()
    say('| level | points | base X: m1 \\| T^v(X) + 1 and m2 \\| T^v(X) - 1 | mu integral (largest rounding error) | left cofactor identity | right cofactor identity | the class gives 3^v distinct bases | tower step: T(X) is the base of the image class (v >= 2) |')
    say('|---|---|---|---|---|---|---|---|')
    examples = []
    for v in (1, 2, 3):
        Lv = L[v]
        cnt = okb = okl = okr = okc = okt = 0; maxerr = mp.mpf(0)
        for lab, zz in pts[v]:
            Ze, n1, n2, m1, m2, r1, r2, X = base_of(Lv, zz)
            t = Tv(X, v)
            okb += (t + 1) % m1 == 0 and (t - 1) % m2 == 0
            mc, err, NL, NR, ok1, ok2 = ldf(Lv, Ze, n1, n2, X)
            maxerr = max(maxerr, err)
            okl += ok1; okr += ok2
            cnt += 1
            if v >= 2 and cnt <= 2 or v == 1 and cnt <= 1:
                examples.append((v, lab, zz, n1, n2, X, mc, NL, NR))
            # the class: 3^v distinct bases mod m1 m2, all on the tooth
            if v <= 2 or cnt <= 43:
                bs = set()
                good = True
                for tt in Lv.J:
                    zt = galois_coords(Lv, zz, tt)
                    _, _, _, _, _, _, _, Xt = base_of(Lv, zt)
                    tv = Tv(Xt, v)
                    good &= (tv + 1) % m1 == 0 and (tv - 1) % m2 == 0
                    bs.add(Xt)
                okc += good and len(bs) == Lv.n
            if v >= 2:
                Lo = L[v - 1]
                a = s161.rel_norm(Lv, Lo, [1 - u for u in Ze]); b = s161.rel_norm(Lv, Lo, [1 + u for u in Ze])
                xa, _ = Lo.coords(a); xb, _ = Lo.coords(b)
                ra = root_of(Lo, xa, m1); rb = root_of(Lo, xb, m2)
                TX = X ** 3 - 3 * X
                okt += TX % m1 == ra and (-TX) % m2 == rb
        say('| %d | %d | %d | %d (%.1e) | %d | %d | %d | %s |' % (v, cnt, okb, cnt if maxerr < 1e-100 else -1, float(maxerr),
                                                           okl, okr, okc, okt if v >= 2 else '-'))
    say()
    say('## 3. Examples (mu in basis 1, c_1 ..; the cofactor norms N(1 - (1 + Z) mu), N(1 + (1 - Z) mu))'); say()
    for v, lab, zz, n1, n2, X, mc, NL, NR in examples:
        say('- level %d, %s: Z = %s; N(1 - Z) = %d, N(1 + Z) = %d; X = %d; mu = %s;' % (v, lab, zz, n1, n2, X, mc))
        say('  T^v(X) + 1 = %d * %d, T^v(X) - 1 = %d * %d.' % (n1, NL, -n2, NR))
    say()
    with open(os.path.join(HERE, 'session162a_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
