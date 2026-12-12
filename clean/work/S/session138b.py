"""Session 138: the reach of the tower, checked on the rows in hand (bases 1..12, rows below 3,000,000 at levels 1..14).

T   the trial of the record: side + rows (r = 1 mod 3), class (leg, ((r - 1) / 3^(k+1)) mod 3), cube / not cube of
    X + 2, X - 2, T^(k-1)(X) + 1, T^(k-1)(X) - 1, X, X + 1, X - 1, 3 T^(k-1)(X) - 1, 3 T^(k-1)(X) + 1; per base and
    pooled.
A   every candidate of sessions138c: quadratic character by class (leg, side, r mod 8), cubic and 9th-power
    character by class (leg, r mod 3^(k+2)) (side + rows), pooled; classes of 9 or more rows constant or not.
QC  the cubic law found in the structural check: y^2 - y - 1 (leg +) and y^2 + y - 1 (leg -), y = T^(k-1)(X), have the
    cubic character of 3 at every row; checked on the rows in hand and at all roots modulo primes (k = 1, 2, 3).
SH  the quadratic shadow: N = y (3y -+ 1) is a square at every row (y = T^(k-1)(X)); for k <= 2, the gears of odd
    exponent in N, the rows with one of them in the slot, and the rows with all of them in the slot.
"""
from collections import defaultdict

import numpy as np
from sympy import factorint, primerange

from session138c import candidates, leg_sym, roots_mod, tc

LIMIT = 3_000_000
KMAX = 14


def cube(a, r):
    a %= r
    if a == 0:
        return None
    return pow(a, (r - 1) // 3, r) == 1


def char3(a, r):
    a %= r
    return pow(a, (r - 1) // 3, r) if a else 0


def main():
    out = []
    pr = out.append
    primes = np.array(list(primerange(5, LIMIT)), dtype=np.int64)
    allrows = []
    for n in range(1, 13):
        X = 6 * n
        x = X % primes
        for k in range(1, KMAX + 1):
            x = ((x * x) % primes * x - 3 * x) % primes
            for r in primes[x == primes - 1]:
                allrows.append((n, int(r), k, 1))
            for r in primes[x == 1]:
                allrows.append((n, int(r), k, -1))
    allrows.sort()
    pr(f"# Session 138: rows in hand, bases 1..12, rows below {LIMIT}, levels 1..{KMAX}: {len(allrows)} rows")
    pr("")
    # tower values mod r
    info = []
    for (n, r, k, leg) in allrows:
        t = [6 * n % r]
        for _ in range(k - 1):
            t.append(tc(t[-1]) % r)
        info.append((n, r, k, leg, t))
    # T: the trial
    names = [("X + 2", lambda t, k: t[0] + 2), ("X - 2", lambda t, k: t[0] - 2),
             ("T^(k-1)(X) + 1", lambda t, k: t[k - 1] + 1), ("T^(k-1)(X) - 1", lambda t, k: t[k - 1] - 1),
             ("X", lambda t, k: t[0]), ("X + 1", lambda t, k: t[0] + 1), ("X - 1", lambda t, k: t[0] - 1),
             ("3 T^(k-1)(X) - 1", lambda t, k: 3 * t[k - 1] - 1), ("3 T^(k-1)(X) + 1", lambda t, k: 3 * t[k - 1] + 1)]
    plus = [z for z in info if z[1] % 3 == 1]
    pr(f"## T: the trial. Side + rows: {len(plus)}, leg +: {sum(1 for z in plus if z[3] == 1)}, "
       f"leg -: {sum(1 for z in plus if z[3] == -1)}")
    pr("")
    classes = [(1, 0), (1, 1), (1, 2), (-1, 0), (-1, 1), (-1, 2)]

    def cls(r, k, leg):
        return (leg, ((r - 1) // 3 ** (k + 1)) % 3)

    sizes = defaultdict(int)
    for (n, r, k, leg, t) in plus:
        sizes[cls(r, k, leg)] += 1
    pr("class sizes (+,0) (+,1) (+,2) (-,0) (-,1) (-,2): " + ", ".join(str(sizes[c]) for c in classes))
    pr("")
    pr("Pooled, cube / not cube per class (+,0) (+,1) (+,2) (-,0) (-,1) (-,2):")
    pr("")
    pr("| number | (+,0) | (+,1) | (+,2) | (-,0) | (-,1) | (-,2) |")
    pr("|---|---|---|---|---|---|---|")
    for (nm, f) in names:
        cnt = defaultdict(lambda: [0, 0])
        for (n, r, k, leg, t) in plus:
            c = cube(f(t, k), r)
            if c is None:
                continue
            cnt[cls(r, k, leg)][0 if c else 1] += 1
        pr(f"| {nm} | " + " | ".join(f"{cnt[c][0]}/{cnt[c][1]}" for c in classes) + " |")
    pr("")
    pr("Per base, cube / not cube per class (+,0) (+,1) (+,2) (-,0) (-,1) (-,2):")
    pr("")
    pr("| base | number | (+,0) | (+,1) | (+,2) | (-,0) | (-,1) | (-,2) |")
    pr("|---|---|---|---|---|---|---|---|")
    for nb in range(1, 13):
        for (nm, f) in names:
            cnt = defaultdict(lambda: [0, 0])
            for (n, r, k, leg, t) in plus:
                if n != nb:
                    continue
                c = cube(f(t, k), r)
                if c is None:
                    continue
                cnt[cls(r, k, leg)][0 if c else 1] += 1
            pr(f"| {nb} | {nm} | " + " | ".join(f"{cnt[c][0]}/{cnt[c][1]}" for c in classes) + " |")
    pr("")
    # A: every candidate, pooled, by class
    pr("## A: every candidate on the rows in hand, pooled over bases (candidates of level k evaluated at rows of "
       "level k; names in terms of y = T^(k-1)(X))")
    pr("")
    pr("Quadratic: classes (leg, side, r mod 8). Cubic: classes (leg, r mod 3^(k+2)), side + rows. 9th: classes "
       "(leg, r mod 3^(k+3)), side + rows. Columns: classes with 9 or more rows / of them constant / exceptions to "
       "the predicted fixed value.")
    pr("")
    acc = {}
    for (n, r, k, leg, t) in info:
        for (name, f, q, c, n9) in candidates(k, leg):
            key = name.replace(f"T^{k - 1}(x)", "y") if k >= 2 else name
            if name.startswith("x") or name.startswith("3 x"):
                key = name
            a = acc.setdefault((leg, key), dict(q=defaultdict(set), qn=defaultdict(int), c=defaultdict(set),
                                                cn=defaultdict(int), n=defaultdict(set), nn=defaultdict(int),
                                                qe=0, ce=0, ne=0, qp=q is not None, cp=c is not None,
                                                np=n9 is not None))
            v = f(t) % r
            if v == 0:
                continue
            side = 1 if r % 3 == 1 else -1
            ql = leg_sym(v, r)
            kq = (side, r % 8)
            a["q"][kq].add(ql)
            a["qn"][kq] += 1
            if q is not None and ql != q(r):
                a["qe"] += 1
            if r % 3 == 1:
                kc = (k, r % 3 ** (k + 2))
                cv = pow(v, (r - 1) // 3, r) == 1
                a["c"][kc].add(cv)
                a["cn"][kc] += 1
                if c is not None and not cv:
                    a["ce"] += 1
                if (r - 1) % 9 == 0:
                    kn = (k, r % 3 ** (k + 3))
                    nv = pow(v, (r - 1) // 9, r) == 1
                    a["n"][kn].add(nv)
                    a["nn"][kn] += 1
                    if n9 is not None and not nv:
                        a["ne"] += 1
    pr("| leg | number | Q classes >= 9 | Q constant | Q exceptions | C classes >= 9 | C constant | C exceptions | "
       "9 classes >= 9 | 9 constant | 9 exceptions |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|")
    for (leg, key), a in sorted(acc.items(), key=lambda z: (-z[0][0], z[0][1])):
        row = [("+" if leg == 1 else "-"), key]
        for (s, nset, e, p) in (("q", "qn", "qe", "qp"), ("c", "cn", "ce", "cp"), ("n", "nn", "ne", "np")):
            big = [kk for kk, m in a[nset].items() if m >= 9]
            const = [kk for kk in big if len(a[s][kk]) == 1]
            row += [str(len(big)), str(len(const)), str(a[e]) if a[p] else "-"]
        pr("| " + " | ".join(row) + " |")
    pr("")
    # QC
    pr("## QC: y^2 - y - 1 (leg +) and y^2 + y - 1 (leg -) against the cubic character of 3")
    pr("")
    exc = tests = 0
    for (n, r, k, leg, t) in plus:
        y = t[k - 1]
        v = (y * y - leg * y - 1) % r
        if v == 0 or r == 3:
            continue
        tests += 1
        if char3(v, r) != char3(3, r):
            exc += 1
    pr(f"rows in hand (side +): {tests} tests, exceptions {exc}")
    for k, lim in ((1, 20000), (2, 40000), (3, 80000)):
        N = 3 ** (k + 1)
        ps = [p for p in primerange(5, lim) if p % (2 * N) == 1]
        tt = ee = 0
        for r in ps:
            for leg in (1, -1):
                for rho in roots_mod(r, k, -leg):
                    y = rho
                    for _ in range(k - 1):
                        y = tc(y) % r
                    v = (y * y - leg * y - 1) % r
                    if v == 0:
                        continue
                    tt += 1
                    if char3(v, r) != char3(3, r):
                        ee += 1
        pr(f"k = {k}, all roots modulo the {len(ps)} primes r = 1 mod {2 * N} below {lim}: {tt} tests, "
           f"exceptions {ee}")
    pr("")
    # SH
    pr("## SH: the quadratic shadow N = y (3y -+ 1), y = T^(k-1)(X), at rows of levels 1 and 2")
    pr("")
    pr("| base | level | leg | N | gears of odd exponent >= 5 | rows of this leg and level | rows with one of them in "
       "the slot | rows with all of them in the slot | (N\\|r) = 1 at every row |")
    pr("|---|---|---|---|---|---|---|---|---|")
    for nb in range(1, 13):
        X = 6 * nb
        for k in (1, 2):
            y = X if k == 1 else tc(X)
            for leg in (1, -1):
                Nv = y * (3 * y - leg)
                fz = factorint(Nv)
                J = sorted(p for p, e in fz.items() if e % 2 == 1 and p >= 5)
                rows = [z for z in info if z[0] == nb and z[2] == k and z[3] == leg]
                one = alls = 0
                okall = True
                for (n, r, kk, lg, t) in rows:
                    if leg_sym(Nv, r) != 1:
                        okall = False
                    e = 1 if r % 3 == 1 else -1
                    s = 2 - e * r
                    inslot = [g for g in J if s % g == 0]
                    if inslot:
                        one += 1
                    if J and len(inslot) == len(J):
                        alls += 1
                pr(f"| {nb} | {k} | {'+' if leg == 1 else '-'} | {Nv} | {J} | {len(rows)} | {one} | {alls} | "
                   f"{okall} |")
    pr("")
    open("C:/dev/clean/work/S/session138b_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:8]))
    print("lines", len(out))


if __name__ == "__main__":
    main()
