"""Session 139: the floor stop as its own part.

W   the window of level k (k = 1, 2, 3), base left out: every tower prime r = +-1 mod N_k below F_k^2, its slot
    s = 2 - r* with the complete factorization, its kind (twin / floor stop / third kind); counts.
A   third kind below F_k^2: one gear at or above F_k, exponent 1, not a tower prime of level k; boundary s = +-F_k^2.
B   floor stops: two or more gears, none +-1 mod N_k, the classes multiply to the sign of s.
P   two-gear floor stops as inverse pairs: s = sigma g h, h = h+ (sigma = +1) or N_k - h+ (sigma = -1).
FC  the floor-cell stops: slots that are products of two of the four level-(k-1) floor numbers 2*3^k +- 1, 4*3^k +- 1.
D   transitions k to k + 1 (k = 1, 2) for the tower primes of level k + 1 below F_k^2.
E   the slot tooth: cofactor m = s / g is g^(-1) mod N_k, and its lift at level k + 1; the two teeth of a gear in the
    window column w (members 1 -+ N_k w) and their move w -> w / 3 from level to level.
X   H3 (d): the floor stops of the windows k = 1, 2 that the laws of K98, K99 remove, per base 1..12 and leg.
C   H3 (c): twin tower primes of the windows k = 1, 2, 3 that a slot law removes, per base and leg.
J   H4 (ii) and SL: the odd part of the shadow y (3y -+ 1) and of (X +- 2) y (3y -+ 1), bases 1..12, levels 1..6.
R   the rows in hand (bases 1..12, rows below 3,000,000, levels 1..14): kind, laws decided by the slot.
"""
import math

import numpy as np
from sympy import factorint, isprime, primerange

OUT = "C:/dev/clean/work/S/session139b_out.txt"
LIMIT = 3_000_000
KMAX = 14


def tc(x):
    return x * x * x - 3 * x


def leg(a, p):
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def Nk(k):
    return 2 * 3 ** (k + 1)


def Fk(k):
    return Nk(k) - 1


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


def fstr(fz, sign=1):
    body = " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(fz.items())) or "1"
    return ("-" if sign < 0 else "") + body


def kind_of(s, F):
    a = abs(s)
    if isprime(a):
        return "twin", {a: 1}
    fz = factorint(a)
    if all(p < F for p in fz):
        return "floor", fz
    return "third", fz


def window(k):
    N, F = Nk(k), Fk(k)
    rows = []
    for r in primerange(5, F * F):
        if r % N in (1, N - 1):
            s = slot(r)
            kd, fz = kind_of(s, F)
            rows.append((r, "+" if r % N == 1 else "-", s, fz, kd))
    return rows


def oddpart(fz):
    return sorted(p for p, e in fz.items() if e % 2 == 1 and p >= 5)


def addfz(*fzs):
    out = {}
    for fz in fzs:
        for p, e in fz.items():
            out[p] = out.get(p, 0) + e
    return out


SMALLQ = list(primerange(5, 400))


def is_square_big(F):
    if F < 0:
        return False
    for q in SMALLQ:
        if leg(F, q) == -1:
            return False
    return math.isqrt(F) ** 2 == F


def strip(F, gears):
    for g in gears:
        while F % g == 0:
            F //= g
    return F


def main():
    out = []
    pr = out.append
    pr("# Session 139: the floor stop as its own part")
    pr("")
    # ---------------- W
    W = {}
    for k in (1, 2, 3):
        W[k] = window(k)
    for k in (1, 2, 3):
        N, F = Nk(k), Fk(k)
        pr(f"## W: the window of level {k} (N_k = {N}, F_k = {F}, F_k^2 = {F * F}), base left out")
        pr("")
        pr("| r | side | slot s | factorization of s | kind | gears >= F_k |")
        pr("|---|---|---|---|---|---|")
        for (r, sd, s, fz, kd) in W[k]:
            big = [p for p in fz if p >= F]
            pr(f"| {r} | {sd} | {s} | {fstr(fz, 1 if s > 0 else -1)} | {kd} | {big if big else ''} |")
        cnt = {kd: sum(1 for z in W[k] if z[4] == kd) for kd in ("twin", "floor", "third")}
        two = sum(1 for z in W[k] if z[4] == "floor" and sum(z[3].values()) == 2)
        cls = sum(1 for z in W[k] if (z[2] - 1) % N != 0)
        pr("")
        pr(f"level {k}: tower primes {len(W[k])}; twin {cnt['twin']} / floor stop {cnt['floor']} / third kind "
           f"{cnt['third']}; floor stops with exactly two gears: {two}; slots not 1 mod N_k: {cls}")
        pr("")
    # ---------------- A
    pr("## A: third kind in the window")
    pr("")
    for k in (1, 2, 3):
        N, F = Nk(k), Fk(k)
        exc = 0
        tests = 0
        for (r, sd, s, fz, kd) in W[k]:
            if kd != "third":
                continue
            tests += 1
            big = [(p, e) for p, e in fz.items() if p >= F]
            if len(big) != 1 or big[0][1] != 1 or big[0][0] % N in (1, N - 1):
                exc += 1
                pr(f"exception: level {k}, r = {r}, s = {s}, {fstr(fz)}")
        bnd = [z[0] for z in W[k] if abs(z[2]) == F * F]
        pr(f"level {k}: third-kind slots {tests}; exceptions (not one big gear of exponent 1, or a big gear +-1 mod "
           f"N_k) {exc}; slots with |s| = F_k^2: {bnd}")
    pr("")
    # ---------------- B, P
    pr("## B and P: the floor stops; two-gear floor stops as inverse pairs")
    pr("")
    for k in (1, 2, 3):
        N, F = Nk(k), Fk(k)
        excB = excP = 0
        pr(f"level {k}:")
        pr("")
        pr("| r | s | sigma | gears (with multiplicity) | classes mod N_k | product of classes mod N_k | two-gear pair "
           "(g, h, h+ = g^(-1) mod N_k, expected h) | ok |")
        pr("|---|---|---|---|---|---|---|---|")
        for (r, sd, s, fz, kd) in W[k]:
            if kd != "floor":
                continue
            sig = 1 if s > 0 else -1
            gl = sorted([p for p, e in fz.items() for _ in range(e)])
            classes = [g % N for g in gl]
            prod = 1
            for c in classes:
                prod = prod * c % N
            okB = len(gl) >= 2 and all(c not in (1, N - 1) for c in classes) and prod == sig % N
            if not okB:
                excB += 1
            pair = ""
            okP = True
            if len(gl) == 2:
                g, h = gl
                hp = pow(g, -1, N)
                exp_h = hp if sig == 1 else N - hp
                okP = (h == exp_h) and ((g * h - sig) % N == 0)
                if not okP:
                    excP += 1
                pair = f"({g}, {h}, {hp}, {exp_h})"
            pr(f"| {r} | {s} | {sig:+d} | {gl} | {classes} | {prod} | {pair} | {okB and okP} |")
        pr("")
        pr(f"level {k}: B exceptions {excB}; P exceptions {excP}")
        pr("")
    # ---------------- FC
    pr("## FC: the floor-cell stops")
    pr("")
    pr("The four level-(k-1) floor numbers below F_k are the numbers +-1 mod N_(k-1) below F_k: 2*3^k - 1, 2*3^k + 1, "
       "4*3^k - 1, 4*3^k + 1. Their four products that are +-1 mod N_k (K87 `floor_cell`):")
    pr("")
    pr("| k | family | slot s | r | r prime | kind at level k | r < F_k^2 |")
    pr("|---|---|---|---|---|---|---|")
    fcexc = 0
    for k in range(1, 13):
        a = 2 * 3 ** k
        fams = [("A1 -(a-1)(a+1)", -(a - 1) * (a + 1)), ("A2 -(2a-1)(2a+1)", -(2 * a - 1) * (2 * a + 1)),
                ("A3 (a-1)(2a-1)", (a - 1) * (2 * a - 1)), ("A4 (a+1)(2a+1)", (a + 1) * (2 * a + 1))]
        for nm, s in fams:
            assert (s - 1) % Nk(k) == 0
            r = 2 - s if s < 0 else s - 2
            ip = isprime(r)
            kd = ""
            if ip:
                kd, _ = kind_of(s, Fk(k))
                if kd != "floor":
                    fcexc += 1
            pr(f"| {k} | {nm} | {s} | {r} | {ip} | {kd} | {r < Fk(k) ** 2} |")
    pr("")
    pr(f"FC exceptions (r prime, not a floor stop): {fcexc}")
    pr("")
    pr("Window floor stops whose slot gears are all level-(k-1) floor numbers (+-1 mod N_(k-1)):")
    pr("")
    for k in (1, 2, 3):
        Nm = Nk(k - 1) if k >= 1 else None
        fl = [z for z in W[k] if z[4] == "floor"]
        cell = [z[0] for z in fl if all(p % Nm in (1, Nm - 1) for p in z[3])]
        pr(f"level {k}: floor stops {len(fl)}; floor-cell ones {len(cell)}: {cell}")
    pr("")
    # ---------------- D
    pr("## D: transitions from level k to level k + 1 (tower primes of level k + 1 below F_k^2)")
    pr("")
    for k in (1, 2):
        N1, F1 = Nk(k + 1), Fk(k + 1)
        breaks = 0
        pr(f"k = {k} to {k + 1}:")
        pr("")
        pr("| r | slot | kind at k | kind at k + 1 | rule holds |")
        pr("|---|---|---|---|---|")
        for (r, sd, s, fz, kd) in W[k]:
            if r % N1 not in (1, N1 - 1):
                continue
            kd1, _ = kind_of(s, F1)
            if kd == "twin":
                ok = kd1 == "twin"
            elif kd == "floor":
                ok = kd1 == "floor"
            else:
                ok = kd1 == ("floor" if all(p < F1 for p in fz) else "third")
            if not ok:
                breaks += 1
            pr(f"| {r} | {s} | {kd} | {kd1} | {ok} |")
        pr("")
        pr(f"k = {k} to {k + 1}: breaks {breaks}")
        pr("")
    # ---------------- E
    pr("## E: the slot tooth")
    pr("")
    tests = exc = 0
    for k in (1, 2, 3):
        N, F = Nk(k), Fk(k)
        N1 = Nk(k + 1)
        for (r, sd, s, fz, kd) in W[k]:
            if kd == "twin":
                continue
            for g in fz:
                if g >= F:
                    continue
                m = s // g
                tests += 1
                if (m - pow(g, -1, N)) % N != 0:
                    exc += 1
                if r % N1 in (1, N1 - 1):
                    lifts = [pow(g, -1, N) + t * N for t in range(3)]
                    hit = [L for L in lifts if (L - pow(g, -1, N1)) % N1 == 0]
                    if len(hit) != 1 or (m - hit[0]) % N1 != 0:
                        exc += 1
    pr(f"cofactor m = s / g against g^(-1) mod N_k, and the one lift of the three at level k + 1: {tests} tests, "
       f"exceptions {exc}")
    pr("")
    pr("The two teeth of a gear g in the window column w (members 1 - N_k w and 1 + N_k w): g | 1 + N_k w at "
       "w = -N_k^(-1) mod g, g | 1 - N_k w at w = N_k^(-1) mod g. From level k to k + 1 the column w of level k + 1 "
       "is the column 3w of level k (`strike_step`, `slot_step`), so each tooth is multiplied by 3^(-1) mod g.")
    pr("")
    pr("| g | 3^(-1) mod g | least P with 3^P = +-1 mod g (sign) | teeth (w+, w-) at k = 1..6 | move w(k+1) = w(k) / 3 "
       "holds |")
    pr("|---|---|---|---|---|")
    for g in primerange(5, 60):
        i3 = pow(3, -1, g)
        P = next(P for P in range(1, g) if pow(3, P, g) in (1, g - 1))
        sg = "+" if pow(3, P, g) == 1 else "-"
        teeth = []
        ok = True
        prev = None
        for k in range(1, 7):
            wp = (-pow(Nk(k), -1, g)) % g
            wm = pow(Nk(k), -1, g)
            teeth.append(f"({wp},{wm})")
            if prev is not None and (prev[0] * i3 - wp) % g != 0:
                ok = False
            prev = (wp, wm)
        pr(f"| {g} | {i3} | {P} ({sg}) | {' '.join(teeth)} | {ok} |")
    pr("")
    # ---------------- laws
    def comps(n, k, L):
        X = 6 * n
        y = X
        for _ in range(k - 1):
            y = tc(y)
        return X, y, 3 * y - L

    def lawlist(n, k, L, factor=True):
        X, y, z = comps(n, k, L)
        fzs = None
        if factor:
            fzs = {"X+2": factorint(X + 2), "X-2": factorint(X - 2), "sh": addfz(factorint(y), factorint(z))}
        vals = {"X+2": (lambda r: 1) if L == 1 else (lambda r: leg(3, r)),
                "X-2": (lambda r: leg(-3, r)) if L == 1 else (lambda r: leg(-1, r)),
                "sh": lambda r: 1}
        nums = {"X+2": X + 2, "X-2": X - 2, "sh": y * z}
        res = []
        names = ["X+2", "X-2", "sh"]
        for mask in range(1, 8):
            sub = [names[i] for i in range(3) if mask >> i & 1]
            F = 1
            for nm in sub:
                F *= nums[nm]
            fz = addfz(*[fzs[nm] for nm in sub]) if factor else None
            J = oddpart(fz) if factor else None
            oddall = sorted(p for p, e in fz.items() if e % 2 == 1) if factor else None
            cell = factor and "sh" not in sub and len(oddall) == 1 and oddall[0] >= 5
            res.append(("*".join(sub), F, J, (lambda r, sub=sub: math.prod(vals[nm](r) for nm in sub)), cell))
        return res

    def base_gears(n):
        X = 6 * n
        return oddpart(factorint(X * X - 4))

    # ---------------- X (H3 d)
    pr("## X: H3 (d), the floor stops of the windows k = 1, 2 removed by the slot laws, per base and leg")
    pr("")
    pr("A law F (a product of X + 2, X - 2 and the shadow sh = y (3y -+ 1), y = T^(k-1)(X)) removes the tower prime r "
       "from the rows of (base, level, leg) by the slot when every gear of odd exponent >= 5 of F (its set J) divides "
       "the slot and (F | r) differs from the law's value. 'cell' marks a K98 cell (F = g c^2, F without the "
       "shadow); 'class' a joint class. Laws with J empty read r mod 24 only and are listed apart.")
    pr("")
    pr("| base | level | leg | floor stops removed (r: law, J, cell/class) | floor stops left | removed by a J-empty law "
       "(class of r only) |")
    pr("|---|---|---|---|---|---|")
    for n in range(1, 13):
        for k in (1, 2):
            for L in (1, -1):
                lw = lawlist(n, k, L)
                rem, left, cls = [], [], []
                for (r, sd, s, fz, kd) in W[k]:
                    if kd != "floor":
                        continue
                    G = set(fz)
                    hits = []
                    chits = []
                    for (nm, F, J, V, cell) in lw:
                        lv = leg(F, r)
                        if lv == 0 or lv == V(r):
                            continue
                        if not J:
                            chits.append(nm)
                        elif set(J) <= G:
                            hits.append(f"{nm} {J} {'cell' if cell else 'class'}")
                    if hits:
                        rem.append(f"{r}: " + "; ".join(hits))
                    else:
                        left.append(str(r))
                    if chits:
                        cls.append(f"{r}: {','.join(chits)}")
                pr(f"| {n} | {k} | {'+' if L == 1 else '-'} | {' / '.join(rem)} | {', '.join(left)} | "
                   f"{' / '.join(cls)} |")
    pr("")
    # ---------------- C (H3 c)
    pr("## C: H3 (c), twin tower primes of the windows removed by a slot law (J not empty)")
    pr("")
    pr("| base | level | leg | r | slot | law | J | law has the shadow | every base gear below F_k |")
    pr("|---|---|---|---|---|---|---|---|---|")
    nC = nC_k98_hyp = 0
    for n in range(1, 13):
        bg = base_gears(n)
        for k in (1, 2, 3):
            hyp = all(g < Fk(k) for g in bg)
            for L in (1, -1):
                lw = lawlist(n, k, L)
                for (r, sd, s, fz, kd) in W[k]:
                    if kd != "twin":
                        continue
                    for (nm, F, J, V, cell) in lw:
                        lv = leg(F, r)
                        if lv == 0 or lv == V(r) or not J:
                            continue
                        if set(J) <= {abs(s)}:
                            nC += 1
                            if "sh" not in nm and hyp:
                                nC_k98_hyp += 1
                            pr(f"| {n} | {k} | {'+' if L == 1 else '-'} | {r} | {s} | {nm} | {J} | {'sh' in nm} | "
                               f"{hyp} |")
    pr("")
    pr(f"twin slots removed by a slot law: {nC}; of them by a law without the shadow at a level where every base gear "
       f"is below F_k: {nC_k98_hyp}")
    pr("")
    # ---------------- J (H4 ii, SL)
    pr("## J: the odd part of the shadow and of (X +- 2) times the shadow, bases 1..12, levels 1..6")
    pr("")
    pr("Levels 1..3: complete factorizations. Levels 4..6: trial division by every prime below F_k, then the "
       "F_k-rough part tested for a square (exact: isqrt); a rough part that is not a square has a gear of odd "
       "exponent at or above F_k, which is not named (factorization capped at F_k).")
    pr("")
    pr("| base | level | leg | form | J (odd gears >= 5) or, levels 4..6, odd gears below F_k + rough part square? | "
       "J outside the base gears | one gear below F_k outside the base gears | J inside the gears below F_k | "
       "gears of X of odd exponent in J |")
    pr("|---|---|---|---|---|---|---|---|---|")
    sl_hits = []
    jin = []
    xg_exc = 0
    for n in range(1, 13):
        X = 6 * n
        bg = set(base_gears(n))
        xg = [p for p, e in factorint(X).items() if p >= 5 and e % 2 == 1]
        for k in range(1, 7):
            F = Fk(k)
            for L in (1, -1):
                Xv, y, z = comps(n, k, L)
                forms = [("sh", y * z, None), ("(X+2)sh", (X + 2) * y * z, X + 2), ("(X-2)sh", (X - 2) * y * z, X - 2)]
                if k <= 3:
                    fy, fz_ = factorint(y), factorint(z)
                    for nm, val, extra in forms:
                        fz = addfz(fy, fz_, factorint(extra) if extra else {})
                        J = oddpart(fz)
                        out_b = [p for p in J if p not in bg]
                        single = len(out_b) == 1 and out_b[0] < F
                        inside = all(p < F for p in J)
                        if single:
                            sl_hits.append((n, k, L, nm, out_b[0], J))
                        if inside:
                            jin.append((n, k, L, nm, J))
                        xin = [p for p in xg if p in J]
                        if nm == "sh" and len(xin) != len(xg):
                            xg_exc += 1
                        pr(f"| {n} | {k} | {'+' if L == 1 else '-'} | {nm} | {J} | {out_b} | {single} | {inside} | "
                           f"{xin} |")
                else:
                    ps = list(primerange(5, F))
                    for nm, val, extra in forms:
                        v = val
                        small = []
                        for p in [2, 3] + ps:
                            e = 0
                            while v % p == 0:
                                v //= p
                                e += 1
                            if e % 2 == 1 and p >= 5:
                                small.append(p)
                        sq = is_square_big(v)
                        out_b = [p for p in small if p not in bg]
                        if sq:
                            jin.append((n, k, L, nm, small))
                            if len(out_b) == 1:
                                sl_hits.append((n, k, L, nm, out_b[0], small))
                        xin = [p for p in xg if p in small]
                        if nm == "sh" and len(xin) != len(xg):
                            xg_exc += 1
                        pr(f"| {n} | {k} | {'+' if L == 1 else '-'} | {nm} | below F_k: {small}; rough part square: "
                           f"{sq} | {out_b} (below F_k) | {sq and len(out_b) == 1} | {sq} | {xin} |")
    pr("")
    pr(f"one gear below F_k outside the base gears (SL): {len(sl_hits)}")
    for h in sl_hits:
        pr(f"  base {h[0]}, level {h[1]}, leg {'+' if h[2] == 1 else '-'}, form {h[3]}: gear {h[4]}, J = {h[5]}")
    pr(f"J inside the gears below F_k: {len(jin)}")
    for h in jin:
        pr(f"  base {h[0]}, level {h[1]}, leg {'+' if h[2] == 1 else '-'}, form {h[3]}: J = {h[4]}")
    pr(f"gears of X of odd exponent missing from J of the shadow: {xg_exc}")
    pr("")
    # ---------------- R
    primes = np.array(list(primerange(5, LIMIT)), dtype=np.int64)
    allrows = []
    for n in range(1, 13):
        x = (6 * n) % primes
        for k in range(1, KMAX + 1):
            x = ((x * x) % primes * x - 3 * x) % primes
            for r in primes[x == primes - 1]:
                allrows.append((n, int(r), k, 1))
            for r in primes[x == 1]:
                allrows.append((n, int(r), k, -1))
    allrows.sort()
    pr(f"## R: the rows in hand, bases 1..12, rows below {LIMIT}, levels 1..{KMAX}: {len(allrows)} rows")
    pr("")
    pr("Laws decided by the slot: J of the law inside the gears of the slot (tested on the integer F with the slot "
       "gears, 2 and 3 divided out: the rest a square).")
    pr("")
    pr("| base | r | level | leg | side | tower prime of its level | slot | factorization | kind | laws decided by "
       "the slot (value ok) |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    ycache = {}
    nexc = 0
    kinds = {"twin": 0, "floor": 0, "third": 0}
    notower = 0
    for (n, r, k, L) in allrows:
        N, F = Nk(k), Fk(k)
        tw = r % N in (1, N - 1)
        if not tw:
            notower += 1
        s = slot(r)
        kd, fz = kind_of(s, F)
        kinds[kd] += 1
        G = set(fz) | {2, 3}
        key = (n, k)
        if key not in ycache:
            X = 6 * n
            y = X
            for _ in range(k - 1):
                y = tc(y)
            ycache[key] = y
        y = ycache[key]
        X = 6 * n
        nums = {"X+2": X + 2, "X-2": X - 2, "sh": y * (3 * y - L)}
        vals = {"X+2": 1 if L == 1 else leg(3, r), "X-2": leg(-3, r) if L == 1 else leg(-1, r), "sh": 1}
        dec = []
        names = ["X+2", "X-2", "sh"]
        for mask in range(1, 8):
            sub = [names[i] for i in range(3) if mask >> i & 1]
            Fv = 1
            for nm in sub:
                Fv *= nums[nm]
            if is_square_big(strip(Fv, G)):
                V = math.prod(vals[nm] for nm in sub)
                lv = leg(Fv, r)
                ok = lv == V
                if not ok:
                    nexc += 1
                dec.append(f"{'*'.join(sub)}{'' if ok else ' FAIL'}")
        pr(f"| {n} | {r} | {k} | {'+' if L == 1 else '-'} | {'+' if r % 3 == 1 else '-'} | {tw} | {s} | "
           f"{fstr(fz, 1 if s > 0 else -1)} | {kd} | {', '.join(dec)} |")
    pr("")
    pr(f"rows {len(allrows)}; not a tower prime of their level: {notower}; kinds: twin {kinds['twin']} / floor stop "
       f"{kinds['floor']} / third kind {kinds['third']}; a decided law failing at a row (a closed cell or class "
       f"holding a row): {nexc}")
    pr("")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("lines", len(out))


if __name__ == "__main__":
    main()
