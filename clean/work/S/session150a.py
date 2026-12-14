"""Session 150: the partner's depth through the norm form of the tower's field K_1 = Q(theta), theta^3 = 3 theta - 1.

Elements of Z[theta] as (a, b, c) = a + b theta + c theta^2. Norm = det of the multiplication matrix (exact).
- t22  : the tower points b = 3^e, 2 * 3^e at level 1: level L = v_3(T(6b)/6), legs factored, all-deep at L?
- nf   : setup checks: units theta, theta - 1 (regulator), N(X -+ theta) = T(X) +- 1 on integers, the form
         Q(X) = Tr(theta X^#) and N(X - theta) - N(X + theta) = 2 - 2 Q(X).
- em   : law EM at the level-1 landings of the seven, the 19 control pairs and the 140 wide pairs: X in Z[theta] with
         {N(X - theta), N(X + theta)} = {6y - 1, 6y + 1}, difference +-2.
Search for EM: for p in {6y - 1, 6y + 1}, the three primes above p are (p, theta - r) with r^3 - 3r + 1 = 0 mod p; a
generator of each is found among small elements of the ideal; every element of norm +-p is +- theta^i (theta - 1)^j
times a generator. xi = X - theta runs over these; the exponents (i, j) run over the box where every real embedding of
xi has |xi_k| >= 0.05 and |xi_k| <= p / 0.05^2 (outside it, |N(xi + 2 theta)| cannot equal the other member: printed
argument in session150.md). Factorizations: sympy factorint, complete, no cap.
Usage: session150a.py t22|nf|em -> session150a_t22.txt, session150a_nf.txt, session150a_em.txt
"""
import math
import os
import sys

import numpy as np
from sympy import factorint, isprime, symbols, expand, Matrix, Poly

HERE = os.path.dirname(os.path.abspath(__file__))
TH = [2 * math.cos(2 * math.pi * k / 9) for k in (1, 2, 4)]  # the three real embeddings of theta


def mul(x, y):
    a, b, c = x
    d, e, f = y
    # theta^3 = 3 theta - 1, theta^4 = 3 theta^2 - theta
    c0 = a * d
    c1 = a * e + b * d
    c2 = a * f + b * e + c * d
    c3 = b * f + c * e
    c4 = c * f
    return (c0 - c3, c1 + 3 * c3 - c4, c2 + 3 * c4)


def norm(x):
    a, b, c = x
    # columns: x*1, x*theta, x*theta^2
    m = [[a, -c, -b], [b, a + 3 * c, 3 * b - c], [c, b, a + 3 * c]]
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def emb(x):
    a, b, c = x
    return [a + b * t + c * t * t for t in TH]


_pw = {}


def pw(x, n):
    """x^n for n >= 0, or the inverse power of a unit for n < 0 (cached)."""
    key = (x, n)
    if key in _pw:
        return _pw[key]
    e = n
    if e < 0:
        x = inv_unit(x)
        e = -e
    r = (1, 0, 0)
    while e:
        if e & 1:
            r = mul(r, x)
        x = mul(x, x)
        e >>= 1
    _pw[key] = r
    return r


_inv = {}


def inv_unit(u):
    # u^-1 = adj / N(u), N(u) = +-1: solve u * v = 1 via the multiplication matrix
    if u in _inv:
        return _inv[u]
    a, b, c = u
    M = Matrix([[a, -c, -b], [b, a + 3 * c, 3 * b - c], [c, b, a + 3 * c]])
    v = M.inv() * Matrix([1, 0, 0])
    _inv[u] = tuple(int(t) for t in v)
    return _inv[u]


TH1 = (0, 1, 0)
TM1 = (-1, 1, 0)
TWOTH = (0, 2, 0)


def roots_mod(p):
    out = []
    CH = 1 << 20
    for s in range(0, p, CH):
        r = np.arange(s, min(p, s + CH), dtype=np.int64)
        v = ((r * r % p) * r - 3 * r + 1) % p
        out += r[v == 0].tolist()
    return out


def generators(p):
    """One element of norm +-p in each prime (p, theta - r), by search over small elements of the ideal."""
    gens = []
    for r in roots_mod(p):
        r2 = r * r % p
        found = None
        B = int(4 * round(p ** (1 / 3))) + 10
        while found is None:
            bs = np.arange(-B, B + 1, dtype=np.int64)
            bb, cc = np.meshgrid(bs, bs, indexing="ij")
            a0 = (-(bb * r % p) - (cc * r2 % p)) % p
            for aa in (a0, a0 - p):
                mask = np.abs(aa) <= B
                for a, b, c in zip(aa[mask].tolist(), bb[mask].tolist(), cc[mask].tolist()):
                    if abs(norm((a, b, c))) == p:
                        found = (a, b, c)
                        break
                if found:
                    break
            B *= 2
        gens.append((r, found))
    return gens


def em_y(y, pr, low=0.05, top=0.05 ** 2, box=80):
    pp, pm = 6 * y + 1, 6 * y - 1
    sols = []
    lo, hi = math.log(low), None
    lth = [math.log(abs(t)) for t in TH]
    lt1 = [math.log(abs(t - 1)) for t in TH]
    for p, other in ((pp, pm), (pm, pp)):
        hi = math.log(p / top)
        for r, g in generators(p):
            lg = [math.log(abs(e)) for e in emb(g)]
            for i in range(-box, box + 1):
                for j in range(-box, box + 1):
                    ls = [lg[k] + i * lth[k] + j * lt1[k] for k in range(3)]
                    if min(ls) < lo or max(ls) > hi:
                        continue
                    xi0 = mul(mul(pw(TH1, i), pw(TM1, j)), g)
                    for sg in (1, -1):
                        xi = tuple(sg * t for t in xi0)
                        n1 = norm(xi)
                        n2 = norm(tuple(xi[k] + TWOTH[k] for k in range(3)))
                        if abs(n1) == p and abs(n2) == other and n1 * n2 > 0 and abs(n1 - n2) == 2:
                            X = (xi[0], xi[1] + 1, xi[2])
                            sols.append((X, n1, n2))
    uniq = sorted(set(sols))
    return uniq


def t22():
    out = ["# Session 150: idea 22a(i), the tower points b = 3^e, 2 * 3^e at level 1 (session150a.py t22)", "",
           "| b | L | leg - = T(6b) - 1 | leg + = T(6b) + 1 | all-deep at L (-, +) | prime (-, +) |",
           "|---|---|---|---|---|---|"]
    for b in (3, 6, 9, 18, 27, 54, 81, 162, 243, 486, 729, 1458, 2187, 4374, 6561, 13122):
        X = 6 * b
        Y = X ** 3 - 3 * X
        yb = Y // 6
        L = 0
        t = yb
        while t % 3 == 0:
            t //= 3
            L += 1
        N = 2 * 3 ** (L + 1)
        cells = []
        deep = []
        prm = []
        for m in (Y - 1, Y + 1):
            f = factorint(m)
            cells.append(f"{m} = " + " * ".join(f"{q}^{e}" if e > 1 else f"{q}" for q, e in sorted(f.items()))
                         + " [" + ", ".join(f"{q} mod {N} = {q % N}" for q in sorted(f)) + "]")
            deep.append(all(q % N in (1, N - 1) for q in f))
            prm.append(isprime(m))
        out.append(f"| {b} | {L} | {cells[0]} | {cells[1]} | {deep[0]}, {deep[1]} | {prm[0]}, {prm[1]} |")
    open(os.path.join(HERE, "session150a_t22.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def nf():
    out = ["# Session 150: setup checks of the norm form of K_1 (session150a.py nf)", ""]
    l1 = [math.log(abs(t)) for t in TH]
    l2 = [math.log(abs(t - 1)) for t in TH]
    reg = abs(l1[0] * l2[1] - l1[1] * l2[0])
    out.append(f"- N(theta) = {norm(TH1)}, N(theta - 1) = {norm(TM1)}, N(theta + 2) = {norm((2, 1, 0))}; "
               f"regulator of <theta, theta - 1> = {reg:.10f}")
    bad = sum(1 for X in range(-200, 201) if norm((X, -1, 0)) != X ** 3 - 3 * X + 1 or norm((X, 1, 0)) != X ** 3 - 3 * X - 1)
    out.append(f"- N(X - theta) = T(X) + 1 and N(X + theta) = T(X) - 1 for X in -200..200: failures {bad}")
    a, b, c = symbols("a b c")
    x = (a, b, c)
    n_minus = expand(norm((a, b - 1, c)))
    n_plus = expand(norm((a, b + 1, c)))
    d = expand(n_minus - n_plus)
    out.append(f"- N(X - theta) with X = a + b theta + c theta^2: {n_minus}")
    out.append(f"- D(X) = N(X - theta) - N(X + theta) = {d}")
    q = expand((2 - d) / 2)
    out.append(f"- Q(X) = (2 - D)/2 = Tr(theta X^#) = {q}")
    H = Matrix([[q.diff(u).diff(w) / 2 for w in x] for u in x])
    out.append(f"- Gram matrix of Q: {H.tolist()}, determinant {H.det()}")
    # spot check of Tr(theta X^#) numerically
    import random
    random.seed(1)
    ok = 0
    for _ in range(50):
        X = tuple(random.randint(-9, 9) for _ in range(3))
        e = emb(X)
        nx = e[0] * e[1] * e[2]
        if abs(nx) < 1e-9:
            continue
        tr = sum(TH[k] * nx / e[k] for k in range(3))
        ok += abs(tr - float(q.subs({a: X[0], b: X[1], c: X[2]}))) < 1e-6
    out.append(f"- numeric check Q(X) = sum theta_k * N(X)/X_k at 50 random X: {ok} agree")
    open(os.path.join(HERE, "session150a_nf.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def em():
    import session146a as S
    from session147a import nearest, in_window, GATE
    OUTSIDE = [(232, 192), (354, 612), (354, 1668), (2209, 1871130), (2628, 798), (2224, 1860), (1600, 688902)]
    pairs = []
    for n, y in OUTSIDE:
        pairs.append(("outside", n, 1, y))
    for n, k in GATE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, k)
        dmin = min(distR[c] for c in deepR)
        for y in sorted(c for c in deepR if distR[c] == dmin):
            if in_window(y):
                pairs.append(("control", n, k, y))
    for n in range(1, 3001):
        if n % 300 == 0:
            S._fac.clear()
            S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, 1)
        if deepR and not deepD:
            dmin = min(distR[c] for c in deepR)
            for y in sorted(c for c in deepR if distR[c] == dmin):
                pairs.append(("wide", n, 1, y))
    out = ["# Session 150: law EM at the level-1 landings (session150a.py em)", ""]
    res = {}
    ys = sorted({y for _, _, _, y in pairs if S.v3(y) == 1} | {282})
    out.append("## Per landing (and the non-twin check 282)")
    out.append("| y | p- | p+ | twin | generators above p+ (r: element, norm) | solutions X = a + b theta + c theta^2 (N(X - theta), N(X + theta)) | EM |")
    out.append("|---|---|---|---|---|---|---|")
    for y in ys:
        sols = em_y(y, out.append)
        res[y] = sols
        gs = generators(6 * y + 1)
        out.append(f"| {y} | {6 * y - 1} | {6 * y + 1} | {S.is_twin(y)} | "
                   + "; ".join(f"{r}: {g}, {norm(g)}" for r, g in gs) + " | "
                   + ("; ".join(f"{X} ({n1}, {n2})" for X, n1, n2 in sols) if sols else "none") + " | "
                   + ("holds" if sols else "FALSE") + " |")
    out.append("")
    out.append("## By set")
    for kind in ("outside", "control", "wide"):
        ps = [(n, k, y) for kd, n, k, y in pairs if kd == kind]
        lv1 = [(n, k, y) for n, k, y in ps if S.v3(y) == 1]
        left = len(ps) - len(lv1)
        hold = [(n, k, y) for n, k, y in lv1 if res[y]]
        fail = [(n, k, y) for n, k, y in lv1 if not res[y]]
        out.append(f"- {kind}: {len(ps)} pairs; level-1 landings {len(lv1)}; left out (landing level >= 2) {left}; "
                   f"EM holds at {len(hold)}, FALSE at {len(fail)}")
        out.append(f"  holds: {hold}")
        out.append(f"  FALSE: {fail}")
    open(os.path.join(HERE, "session150a_em.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def emx():
    """EM again with the box widened: every real embedding of xi = X - theta in [1e-12, p * 1e24], exponents +-300."""
    ys = [3, 12, 30, 33, 147, 192, 282, 798, 1668, 1860, 7140, 12873, 27717, 38577, 122682, 688902, 1871130]
    out = ["# Session 150: EM with the widened box (session150a.py emx)", "",
           "Box: every real embedding of xi = X - theta between 1e-12 and p * 1e24; unit exponents i, j in -300..300.",
           "", "| y | solutions in the box of session150a_em.txt | solutions in the widened box | new |", "|---|---|---|---|"]
    for y in ys:
        a = em_y(y, None)
        b = em_y(y, None, low=1e-12, top=1e-24, box=300)
        new = sorted(set(b) - set(a))
        out.append(f"| {y} | {len(a)} | {len(b)} | {new if new else 'none'} |")
    open(os.path.join(HERE, "session150a_emx.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def conic():
    """A_1 as a cone over a conic: Q(a, b, c) = -6ab + 3ac - 3b^2 + 3c^2 = 0. Rational parametrization through the
    rational point (1, 0, 0): D(s, t) = (s^2 - t^2, s(t - 2s), t(t - 2s)). On the line X = m D: N(mD - theta) =
    A(D) m^3 + B(D) m + 1 and N(mD + theta) = A(D) m^3 + B(D) m - 1, A = N(D), B = Tr((theta^2 - 3) D)."""
    s, t, m = symbols("s t m")
    a, b, c = symbols("a b c")
    D = (s ** 2 - t ** 2, s * (t - 2 * s), t * (t - 2 * s))
    q = -6 * a * b + 3 * a * c - 3 * b ** 2 + 3 * c ** 2
    out = ["# Session 150: the aligned cone A_1 (session150a.py conic)", ""]
    out.append(f"- Q(D(s, t)) = {expand(q.subs({a: D[0], b: D[1], c: D[2]}, simultaneous=True))}")
    nm = expand(norm((m * D[0], m * D[1] - 1, m * D[2])))
    np_ = expand(norm((m * D[0], m * D[1] + 1, m * D[2])))
    out.append(f"- N(mD - theta) - N(mD + theta) = {expand(nm - np_)}")
    A = expand(norm(D))
    Bp = Poly(nm, m)
    out.append(f"- N(mD - theta) as a polynomial in m: coefficients (m^3, m^2, m, 1) = "
               f"{[expand(Bp.coeff_monomial(m ** e)) for e in (3, 2, 1, 0)]}")
    out.append(f"- A(s, t) = N(D(s, t)) = {A}")
    out.append("")
    out.append("Directions (s, t) and their cubics 6y = A m^3 + B m (D divided by the gcd g of its coordinates):")
    out.append("| (s, t) | D / g | A | B | first values y = (A m^3 + B m)/6 for m = 1..8 (integral, >= 1) |")
    out.append("|---|---|---|---|---|")
    from math import gcd
    seen = set()
    for s0 in range(-3, 4):
        for t0 in range(-3, 4):
            if (s0, t0) == (0, 0) or gcd(s0, t0) != 1:
                continue
            d = [int(e.subs({s: s0, t: t0})) for e in D]
            g = gcd(gcd(abs(d[0]), abs(d[1])), abs(d[2]))
            if g == 0:
                continue
            d = tuple(e // g for e in d)
            if d in seen or tuple(-e for e in d) in seen:
                continue
            seen.add(d)
            co = [norm((m0 * d[0], m0 * d[1] - 1, m0 * d[2])) - 1 for m0 in (1, 2)]
            A0 = norm(d)
            B0 = co[0] - A0
            ys = []
            for m0 in range(1, 9):
                v = A0 * m0 ** 3 + B0 * m0
                if v % 6 == 0 and v > 0:
                    ys.append(v // 6)
            out.append(f"| ({s0}, {t0}) | {d} | {A0} | {B0} | {ys} |")
    out.append("")
    out.append("The solutions of session150a_em.txt written as X = m * D (D primitive):")
    sols = {3: (3, 0, 0), 12: (3, 0, -3), 30: (4, 0, -4), 33: (6, 0, 0), 147: (56, -7, -21), 282: (12, 0, 0),
            27717: (49050, -5916, -17034)}
    for y, X in sols.items():
        g = gcd(gcd(abs(X[0]), abs(X[1])), abs(X[2]))
        d = tuple(e // g for e in X)
        out.append(f"- y = {y}: X = {X} = {g} * {d}; Q(D) = {-6 * d[0] * d[1] + 3 * d[0] * d[2] - 3 * d[1] ** 2 + 3 * d[2] ** 2}; "
                   f"A = N(D) = {norm(d)}; N(X - theta) = {norm((X[0], X[1] - 1, X[2]))}, N(X + theta) = {norm((X[0], X[1] + 1, X[2]))}")
    out.append("")
    out.append("The direction D = 1 - theta^2 = (1, 0, -1): 6y = 3m^3 - 3m, both members 3m^3 - 3m -+ 1 norms:")
    out.append("| m | y | 6y - 1 | 6y + 1 | every prime +-1 mod 18 or an inert cube |")
    out.append("|---|---|---|---|---|")
    for m0 in range(2, 13):
        v = 3 * m0 ** 3 - 3 * m0
        y = v // 6
        cells = []
        for mm in (v - 1, v + 1):
            f = factorint(mm)
            cells.append(f"{mm} = " + " * ".join(f"{q}^{e}" if e > 1 else f"{q}" for q, e in sorted(f.items())))
            ok = all(q % 18 in (1, 17) or e % 3 == 0 for q, e in f.items())
        deep = all(all(q % 18 in (1, 17) or e % 3 == 0 for q, e in factorint(mm).items()) for mm in (v - 1, v + 1))
        out.append(f"| {m0} | {y} | {cells[0]} | {cells[1]} | {deep} |")
    open(os.path.join(HERE, "session150a_conic.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    {"t22": t22, "nf": nf, "em": em, "emx": emx, "conic": conic}[sys.argv[1]]()
