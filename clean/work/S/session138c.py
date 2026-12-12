"""Session 138: the reach of the tower, structural check.

For each level k = 1, 2, 3 and each leg, the primes r = +-1 mod 2 * 3^(k+1) in a range. The roots rho of the leg
polynomial P = T^k(x) -+ 1 modulo r are the rows at r over all bases (X = 6n runs over every residue; base class
n = rho / 6 mod r). A character fixed by an identity m F = c G^d + P H takes one value at all roots. A candidate is
"not fixed" when two roots modulo one prime give two values (two bases, one row prime).

Tests:
  Q   quadratic characters of the candidates (all primes in range);
  C   cubic characters (primes r = 1 mod 3), compared as the actual value F^((r-1)/3) mod r at one r;
  N   9th-power characters (primes r = 1 mod 9);
  SG  sign of each candidate at the real roots of P;
  U   the root u (u + 1/u = rho): u is a 3^j-th power iff 3^(k+1+j) | r - 1 (side +), j = 1, 2;
  S   R4 for d = 3: primes r = 1 mod 2 * 3^(k+1) with g | r - 2: cubic character of g at r by class r mod 3^(k+2);
  ID  the polynomial identities behind the fixed characters, reduced modulo P with sympy (k = 1, 2, 3).
"""
import math
from collections import defaultdict

import numpy as np
from sympy import Poly, primerange, sqrt_mod, symbols, expand

x_ = symbols("x")


def tc(v):
    return v * v * v - 3 * v


def dickson(a, v):
    d0, d1 = 2, v
    if a == 0:
        return d0
    for _ in range(a - 1):
        d0, d1 = d1, v * d1 - d0
    return d1


def tower(X, k):
    t = [X]
    for _ in range(k - 1):
        t.append(tc(t[-1]))
    return t  # t[j] = T^j(X), j = 0..k-1


def prod(vals):
    out = 1
    for v in vals:
        out = out * v
    return out


def candidates(k, leg):
    """(name, function of tower list t, predicted quadratic, predicted cubic, predicted 9th).
    leg = +1 for P = T^k + 1 (T^k(X) = -1 at rows), -1 for P = T^k - 1.
    Predicted values: None (not fixed), or a function of r giving the fixed character value; for cubes 'one'."""
    m = -leg  # T^k(X) = m at rows
    cands = []

    def add(name, f, q=None, c=None, n9=None):
        cands.append((name, f, q, c, n9))

    def ls_const(a):
        return lambda r: leg_sym(a, r)

    for j in range(k):
        jj = j
        nm = "x" if j == 0 else f"T^{j}(x)"
        add(f"{nm} + 2", lambda t, jj=jj: t[jj] + 2, q=ls_const(1) if leg == 1 else ls_const(3))
        add(f"{nm} - 2", lambda t, jj=jj: t[jj] - 2, q=ls_const(-3) if leg == 1 else ls_const(-1))
        add(f"{nm} + 1", lambda t, jj=jj: t[jj] + 1)
        add(f"{nm} - 1", lambda t, jj=jj: t[jj] - 1)
        add(f"{nm} + 3", lambda t, jj=jj: t[jj] + 3)
        add(f"{nm} - 3", lambda t, jj=jj: t[jj] - 3)
        cube_p = "one" if (j == k - 1 and leg == 1) else None
        cube_m = "one" if (j == k - 1 and leg == -1) else None
        add(f"3 {nm} - 1", lambda t, jj=jj: 3 * t[jj] - 1, c=cube_p)
        add(f"3 {nm} + 1", lambda t, jj=jj: 3 * t[jj] + 1, c=cube_m)
    add("x", lambda t: t[0])
    add("x^2 - 1", lambda t: t[0] ** 2 - 1)
    add("x^2 - 2", lambda t: t[0] ** 2 - 2)
    add("x^2 - 3", lambda t: t[0] ** 2 - 3)
    add("x^2 - x - 1", lambda t: t[0] ** 2 - t[0] - 1)
    add("W", lambda t: prod(t[j] - 1 for j in range(k)))
    add("V", lambda t: prod(t[j] + 1 for j in range(k)))
    add("(x + 2) W", lambda t: (t[0] + 2) * prod(t[j] - 1 for j in range(k)))
    add("y (3y - 1)", lambda t: t[k - 1] * (3 * t[k - 1] - 1), q=ls_const(1) if leg == 1 else None)
    add("y (3y + 1)", lambda t: t[k - 1] * (3 * t[k - 1] + 1), q=ls_const(1) if leg == -1 else None)
    add("3y^2 - 7", lambda t: 3 * t[k - 1] ** 2 - 7, c="one")
    for a in (4, 5, 7):
        Da_m = dickson(a, m)
        add(f"3 D_{a}(y) + D_{a}({m})", lambda t, a=a, Da_m=Da_m: 3 * dickson(a, t[k - 1]) + Da_m, c="one")
    if k >= 2:
        add("E_2(z) - T^k (z = T^(k-2)(x))",
            lambda t: t[k - 2] ** 9 - tc(tc(t[k - 2])) + m, c="one", n9="one")
    add("2", lambda t: 2)
    add("3", lambda t: 3)
    return cands


def leg_sym(a, r):
    a %= r
    if a == 0:
        return 0
    return 1 if pow(a, (r - 1) // 2, r) == 1 else -1


def roots_mod(r, k, m):
    xs = np.arange(r, dtype=np.int64)
    v = xs.copy()
    for _ in range(k):
        v = ((v * v) % r * v - 3 * v) % r
    return [int(a) for a in xs[v == (m % r)]]


def main():
    out = []
    pr = out.append
    pr("# Session 138: structural check of the fixed characters (roots of the leg polynomial modulo r)")
    pr("")
    ranges = {1: 6000, 2: 30000, 3: 80000}
    for k in (1, 2, 3):
        N = 3 ** (k + 1)
        primes = [p for p in primerange(5, ranges[k]) if p % (2 * N) in (1, 2 * N - 1)]
        for leg in (1, -1):
            m = -leg
            cands = candidates(k, leg)
            # stats[name] = [primes tested Q, nonconst Q, exc Q, first instance Q, tested C, nonconst C, exc C, inst C,
            #                tested 9, nonconst 9, exc 9, inst 9]
            st = {c[0]: dict(qt=0, qn=0, qe=0, qi="", ct=0, cn=0, ce=0, ci="", nt=0, nn=0, ne=0, ni="")
                  for c in cands}
            u_tests = u_exc = 0
            for r in primes:
                rts = roots_mod(r, k, m)
                if len(rts) != 3 ** k:
                    pr(f"!! k={k} leg={leg} r={r}: {len(rts)} roots")
                inv6 = pow(6, -1, r)
                towers = []
                for rho in rts:
                    tt = [rho]
                    for _ in range(k - 1):
                        tt.append(tc(tt[-1]) % r)
                    towers.append(tt)
                side_plus = (r % 3 == 1)
                for (name, f, q, c, n9) in cands:
                    vals = [f(t) % r for t in towers]
                    s = st[name]
                    # quadratic
                    qv = [(rho, leg_sym(v, r)) for rho, v in zip(rts, vals) if v % r]
                    if len(qv) >= 2:
                        s["qt"] += 1
                        dist = sorted(set(b for _, b in qv))
                        if len(dist) > 1:
                            s["qn"] += 1
                            if not s["qi"]:
                                a1 = next(z for z in qv if z[1] == dist[0])
                                a2 = next(z for z in qv if z[1] == dist[1])
                                s["qi"] = (f"r={r}: n={a1[0] * inv6 % r} ({a1[1]:+d}), "
                                           f"n={a2[0] * inv6 % r} ({a2[1]:+d})")
                        if q is not None and any(b != q(r) for _, b in qv):
                            s["qe"] += 1
                    # cubic and 9th
                    for (key, d, pred) in (("c", 3, c), ("n", 9, n9)):
                        if (r - 1) % d:
                            continue
                        cv = [(rho, pow(v, (r - 1) // d, r)) for rho, v in zip(rts, vals) if v % r]
                        if len(cv) < 2:
                            continue
                        s[key + "t"] += 1
                        dist = sorted(set(b for _, b in cv))
                        if len(dist) > 1:
                            s[key + "n"] += 1
                            if not s[key + "i"]:
                                a1 = next(z for z in cv if z[1] == dist[0])
                                a2 = next(z for z in cv if z[1] == dist[1])
                                tag = lambda b: "power" if b == 1 else "not"
                                s[key + "i"] = (f"r={r}: n={a1[0] * inv6 % r} ({tag(a1[1])}), "
                                                f"n={a2[0] * inv6 % r} ({tag(a2[1])})")
                        if pred == "one" and any(b != 1 for _, b in cv):
                            s[key + "e"] += 1
                # the root u
                if side_plus:
                    for rho in rts:
                        dsc = (rho * rho - 4) % r
                        sq = sqrt_mod(dsc, r)
                        u = (rho + sq) * pow(2, -1, r) % r
                        order_u = None
                        for o in ([N] if leg == 1 else [2 * N]):
                            if pow(u, o, r) == 1 and pow(u, o // 3, r) != 1:
                                order_u = o
                        if order_u is None:
                            u_exc += 1
                        for j in (1, 2):
                            if (r - 1) % (3 ** j):
                                continue
                            u_tests += 1
                            is_pow = pow(u, (r - 1) // 3 ** j, r) == 1
                            pred = (r - 1) % (3 ** (k + 1 + j)) == 0
                            if is_pow != pred:
                                u_exc += 1
            pr(f"## level k = {k}, leg {'+' if leg == 1 else '-'} (P = T^{k}(x) {'+' if leg == 1 else '-'} 1), "
               f"primes r = +-1 mod {2 * N} below {ranges[k]}: {len(primes)}")
            pr("")
            pr("| candidate | Q primes | Q two values | Q exceptions to the fixed value | Q instance | C primes | "
               "C two values | C exceptions | C instance | 9 primes | 9 two values | 9 exceptions | 9 instance |")
            pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for (name, f, q, c, n9) in cands:
                s = st[name]
                qp = "fixed" if q is not None else "-"
                cp = "fixed" if c is not None else "-"
                pr(f"| {name} | {s['qt']} | {s['qn']} | {s['qe'] if q is not None else '-'} | {s['qi']} | "
                   f"{s['ct']} | {s['cn']} | {s['ce'] if c is not None else '-'} | {s['ci']} | "
                   f"{s['nt']} | {s['nn']} | {s['ne'] if n9 is not None else '-'} | {s['ni']} |")
            pr("")
            pr(f"U (the root u, side + primes): {u_tests} tests (3^j-th power iff 3^(k+1+j) | r - 1, j = 1, 2; "
               f"and the order of u), exceptions {u_exc}")
            pr("")
            # sign test at the real roots
            if leg == 1:
                th = [2 * math.cos(2 * math.pi * a / N) for a in range(1, N // 2 + 1) if a % 3]
            else:
                th = [-2 * math.cos(2 * math.pi * a / N) for a in range(1, N // 2 + 1) if a % 3]
            pr(f"Sign at the {len(th)} real roots of P:")
            pr("")
            pr("| candidate | + | - | 0 |")
            pr("|---|---|---|---|")
            for (name, f, q, c, n9) in cands:
                vals = [f(tower(t, k)) for t in th]
                pos = sum(1 for v in vals if v > 1e-9)
                neg = sum(1 for v in vals if v < -1e-9)
                pr(f"| {name} | {pos} | {neg} | {len(vals) - pos - neg} |")
            pr("")
    # S: R4 for d = 3
    pr("## S: the cubic character of a slot gear g at r (side +, r = 1 mod 2 * 3^(k+1), g | r - 2)")
    pr("")
    for k in (1, 2):
        N = 3 ** (k + 1)
        lim = 400000
        primes = [p for p in primerange(5, lim) if p % (2 * N) == 1]
        pr(f"### k = {k}: primes r = 1 mod {2 * N} below {lim}: {len(primes)} (each a row of both legs at "
           f"{3 ** k} base classes)")
        pr("")
        pr(f"| g | r with g in the slot | classes r mod {3 ** (k + 2)} with 2 or more | classes with both values | "
           f"instance (two r, one class, cube / not cube) |")
        pr("|---|---|---|---|---|")
        for g in (5, 7, 11, 13, 17, 19, 23):
            cls = defaultdict(list)
            for r in primes:
                if (r - 2) % g == 0:
                    cls[r % (3 ** (k + 2))].append((r, pow(g, (r - 1) // 3, r) == 1))
            tot = sum(len(v) for v in cls.values())
            big = [c for c, v in cls.items() if len(v) >= 2]
            both = [c for c in big if len(set(b for _, b in cls[c])) == 2]
            inst = ""
            if both:
                v = cls[both[0]]
                a = next(z for z in v if z[1])
                b = next(z for z in v if not z[1])
                inst = f"class {both[0]}: r = {a[0]} (cube), r = {b[0]} (not)"
            pr(f"| {g} | {tot} | {len(big)} | {len(both)} | {inst} |")
        pr("")
    # ID: polynomial identities
    pr("## ID: the identities modulo the leg polynomial (sympy remainders)")
    pr("")
    pr("| k | identity | remainder modulo P |")
    pr("|---|---|---|")
    for k in (1, 2, 3):
        t = tower(x_, k)
        Tk = expand(tc(t[k - 1]))
        W = expand(prod(t[j] - 1 for j in range(k)))
        V = expand(prod(t[j] + 1 for j in range(k)))
        y = t[k - 1]
        Pp = Poly(Tk + 1, x_)
        Pm = Poly(Tk - 1, x_)
        ids = [
            ("T^k + 2 - (x + 2) W^2 (exact)", expand(Tk + 2 - (x_ + 2) * W ** 2), None),
            ("T^k - 2 - (x - 2) V^2 (exact)", expand(Tk - 2 - (x_ - 2) * V ** 2), None),
            ("(x + 2) - ((x + 2) W)^2 mod P+", (x_ + 2) - ((x_ + 2) * W) ** 2, Pp),
            ("-3 (x - 2) - ((x - 2) V)^2 mod P+", -3 * (x_ - 2) - ((x_ - 2) * V) ** 2, Pp),
            ("3 (x + 2) - ((x + 2) W)^2 mod P-", 3 * (x_ + 2) - ((x_ + 2) * W) ** 2, Pm),
            ("-(x - 2) - ((x - 2) V)^2 mod P-", -(x_ - 2) - ((x_ - 2) * V) ** 2, Pm),
            ("(3y - 1) - y^3 mod P+", (3 * y - 1) - y ** 3, Pp),
            ("(3y + 1) - y^3 mod P-", (3 * y + 1) - y ** 3, Pm),
            ("(3y^2 - 7) - (y^2 - 2)^3 mod P+", (3 * y ** 2 - 7) - (y ** 2 - 2) ** 3, Pp),
            ("(3y^2 - 7) - (y^2 - 2)^3 mod P-", (3 * y ** 2 - 7) - (y ** 2 - 2) ** 3, Pm),
            ("y (3y - 1) - y^4 mod P+", y * (3 * y - 1) - y ** 4, Pp),
            ("y (3y + 1) - y^4 mod P-", y * (3 * y + 1) - y ** 4, Pm),
        ]
        for (nm, expr, P) in ids:
            if P is None:
                rem = expand(expr)
            else:
                rem = Poly(expand(expr), x_).rem(P).as_expr()
            pr(f"| {k} | {nm} | {rem} |")
    pr("")
    open("C:/dev/clean/work/S/session138c_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:5]))
    print("lines", len(out))


if __name__ == "__main__":
    main()
