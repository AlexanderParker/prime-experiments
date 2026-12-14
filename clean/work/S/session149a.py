"""Session 149: the base on y's double tooth (K64), read as an integer against the walk's objects.

For a landing y of level v (y = 3^v w), members p- = 6y - 1, p+ = 6y + 1, Q = p- p+ = 36y^2 - 1:
- S+(q), S-(q): classes r mod q with T^v(6r) = +1, -1 mod q, by direct search over all r (numpy, chunked).
- Double-tooth bases: sign + : n mod p+ in S-(p+), n mod p- in S+(p-)  (T^v(6n)/6 = +y mod Q);
                      sign - : n mod p+ in S+(p+), n mod p- in S-(p-)  (T^v(6n)/6 = -y mod Q).
  n''_s = least base >= 1 of sign s (CRT over the 9^v pairs), checked exactly; t_s = (m' - s y) / Q.
- Walk objects (as in session148a.py): own base n; every column of every shortest walk to y (cap 400); for each walk's
  last step the return member M, the landed member d, the cofactor c = M / d and its column colof(c).
- DTO: Delta(y) = {n''_s - o}; one delta_v common to every landing of level v?
- A0: an object o with T^v(6o)/6 = +-y mod Q.
- SYM: n''_- = Q - max of the sign + set in [1, Q).
- Real tower coordinate phi(z) = arccosh(3z): 3^v phi(n''_s) - 2 phi(y) against ln(6 t_s).
Factorizations: sympy factorint, complete, no cap.
Usage: session149a.py gate -> session149a_out.txt ; session149a.py wide -> session149a_wide.txt
"""
import math
import os
import sys

import numpy as np

import session146a as S
from session147a import nearest, in_window, GATE

HERE = os.path.dirname(os.path.abspath(__file__))
OUTSIDE = [(232, 192), (354, 612), (354, 1668), (2209, 1871130), (2628, 798), (2224, 1860), (1600, 688902)]
BRIEF = {3: (8, -1), 12: (197, -1), 18: (159, -1), 45: (650, -1), 192: (118688, 1), 798: (462146, 1),
         612: (163147, 1)}
CH = 1 << 20
_sets = {}


def base_sets(q, v):
    """(S+(q), S-(q)) by direct search over every residue r mod q."""
    if (q, v) in _sets:
        return _sets[(q, v)]
    plus, minus = [], []
    for start in range(0, q, CH):
        r = np.arange(start, min(q, start + CH), dtype=np.int64)
        x = (6 * r) % q
        for _ in range(v):
            x = ((x * x % q) * x - 3 * x) % q
        plus += r[x == 1].tolist()
        minus += r[x == q - 1].tolist()
    _sets[(q, v)] = (plus, minus)
    return plus, minus


def tv(x, v):
    for _ in range(v):
        x = x * x * x - 3 * x
    return x


def tv_mod(x, v, m):
    x %= m
    for _ in range(v):
        x = (x * x * x - 3 * x) % m
    return x


def dt_sets(y, v):
    pm, pp = 6 * y - 1, 6 * y + 1
    Q = pm * pp
    Spp, Smp = base_sets(pp, v)
    Spm, Smm = base_sets(pm, v)
    inv = pow(pp, -1, pm)

    def crt(a, b):  # n = a mod pp, n = b mod pm
        return (a + pp * ((b - a) * inv % pm)) % Q

    plus = sorted(crt(a, b) for a in Smp for b in Spm)
    minus = sorted(crt(a, b) for a in Spp for b in Smm)
    return Q, plus, minus, (len(Spp), len(Smp), len(Spm), len(Smm))


def phi(z):
    return math.acosh(3 * z) if z >= 1 else float("nan")


def objects(n, y, predR):
    walks = S.walks_to(predR, y, S.WALK_CAP)
    obj = [("n", n)]
    cols = sorted({x for wk in walks for x, _, _ in wk})
    obj += [("x", x) for x in cols]
    seen = set()
    for wk in walks:
        xr, _, _ = wk[-2]
        _, M, d = wk[-1]
        c = M // d
        for tag, val in (("M", M), ("d", d), ("c", c)):
            if (tag, val) not in seen:
                seen.add((tag, val))
                obj.append((tag, val))
        if c > 1 and c % 6 in (1, 5) and ("cc", S.colof(c)) not in seen:
            seen.add(("cc", S.colof(c)))
            obj.append(("cc", S.colof(c)))
    return obj, walks


def read(n, k, y, predR, pr, full):
    v = S.v3(y)
    Q, plus, minus, sizes = dt_sets(y, v)
    res = {"v": v, "y": y, "n": n, "k": k}
    ok = True
    for s, lst in ((1, plus), (-1, minus)):
        nn = lst[0] if lst[0] != 0 else lst[1]
        X = tv(6 * nn, v)
        m = X // 6
        assert X % 6 == 0 and (m - s * y) % Q == 0
        t = (m - s * y) // Q
        res[s] = (nn, t)
    sym = (res[-1][0] == Q - plus[-1])
    obj, walks = objects(n, y, predR)
    delta = set()
    for s in (1, -1):
        for _, o in obj:
            delta.add(res[s][0] - o)
    a0 = []
    for tag, o in obj:
        m = tv_mod(6 * o, v, 6 * Q) // 6
        if m % Q == y % Q:
            a0.append((tag, o, "+"))
        elif m % Q == (-y) % Q:
            a0.append((tag, o, "-"))
    res.update(Q=Q, sym=sym, delta=delta, a0=a0, nobj=len(obj), sizes=sizes, nplus=len(plus))
    sbest = 1 if res[1][0] <= res[-1][0] else -1
    nb, tb = res[sbest]
    real = 3 ** v * phi(nb) - 2 * phi(y)
    lt = math.log(6 * tb) if tb >= 1 else float("nan")
    res.update(real=(sbest, phi(nb), phi(y) / 3 ** v, real, lt))
    if full:
        pr(f"- landing y = {y} (n = {n}, k = {k}), level {v}: p- = {6 * y - 1}, p+ = {6 * y + 1}, Q = {Q} = 36y^2 - 1; "
           f"|S+(p+)|, |S-(p+)|, |S+(p-)|, |S-(p-)| = {sizes}; double-tooth classes per sign {len(plus)}")
        pr(f"    least double-tooth base: sign + n'' = {res[1][0]} (t = {res[1][1]}); sign - n'' = {res[-1][0]} "
           f"(t = {res[-1][1]}); SYM {'holds' if sym else 'FALSE'}")
        pr(f"    real tower coordinate: least is sign {'+' if sbest == 1 else '-'}; phi(n'') = {phi(nb):.9f}; "
           f"phi(y)/3^v (angle of y's real level-v base) = {phi(y) / 3 ** v:.9f}; real base of y = "
           f"{2 * math.cosh(phi(y) / 3 ** v) / 6:.9f}; 3^v phi(n'') - 2 phi(y) = {real:.9f}; ln(6t) = {lt:.9f}")
        pr(f"    walk objects ({len(obj)}; {len(walks)} shortest walk(s)), each as: tag value [phi] | n''_+ - o | n''_- - o:")
        for tag, o in obj:
            pr(f"      {tag} {o} [{phi(o):.6f}] | {res[1][0] - o} | {res[-1][0] - o}")
        pr(f"    A0 (object o with T^v(6o)/6 = +-y mod Q): {a0 if a0 else 'none'}")
    return res


def dto(rows, pr):
    for v in sorted({r["v"] for r in rows}):
        lv = [r for r in rows if r["v"] == v]
        inter = None
        first_empty = None
        for r in lv:
            inter = set(r["delta"]) if inter is None else inter & r["delta"]
            if not inter and first_empty is None:
                first_empty = (r["n"], r["y"])
        pair = None
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                if not (lv[i]["delta"] & lv[j]["delta"]):
                    pair = ((lv[i]["n"], lv[i]["y"]), (lv[j]["n"], lv[j]["y"]))
                    break
            if pair:
                break
        pr(f"- level {v}: {len(lv)} (base, landing) pairs; common offsets over all of them: "
           f"{sorted(inter) if inter else 'none'}; running intersection first empty at (n, y) = {first_empty}; "
           f"first pair with disjoint offset sets: {pair}")
        return_ok = bool(inter)
    return None


def table(rows, pr):
    pr("| n | k | y | v | n''_+ (t_+) | n''_- (t_-) | SYM | 3^v phi(n'') - 2 phi(y) | ln(6t) | A0 |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sb, _, _, real, lt = r["real"]
        pr(f"| {r['n']} | {r['k']} | {r['y']} | {r['v']} | {r[1][0]} ({r[1][1]}) | {r[-1][0]} ({r[-1][1]}) | "
           f"{'holds' if r['sym'] else 'FALSE'} | {real:.6f} | {lt:.6f} | "
           f"{', '.join(f'{a}={b} ({c})' for a, b, c in r['a0']) if r['a0'] else 'none'} |")


def gate():
    out = []
    pr = out.append
    pr("# Session 149: the base on y's double tooth, read against the walk (session149a.py gate)")
    pr("")
    pr("S(p) by direct search over every residue. Every factorization complete (sympy factorint, no cap).")
    pr("")
    pr("## Base-set check against session147a.base_classes (q < 2000)")
    from session147a import base_classes
    bad = 0
    tested = 0
    for q in range(5, 2000):
        if S.prime(q):
            for v in (1, 2):
                tested += 1
                if tuple(map(sorted, base_classes(q, v))) != tuple(map(sorted, base_sets(q, v))):
                    bad += 1
    pr(f"{tested} (prime, level) pairs, mismatches {bad}")
    rows = []
    pr("")
    pr("## The seven landings outside their own window")
    for n, y in OUTSIDE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, 1)
        rows.append(read(n, 1, y, predR, pr, True))
    pr("")
    pr("## Control: the in-window nearest landings of the 14 gate bases")
    for n, k in GATE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, k)
        dmin = min(distR[c] for c in deepR)
        for y in sorted(c for c in deepR if distR[c] == dmin):
            if in_window(y):
                rows.append(read(n, k, y, predR, pr, True))
    pr("")
    pr("## G: the brief's least double-tooth bases")
    for y, (nn, s) in sorted(BRIEF.items()):
        r = next(r for r in rows if r["y"] == y)
        got = min((r[1][0], 1), (r[-1][0], -1))
        pr(f"- y = {y}: brief {nn} (sign {'+' if s == 1 else '-'}); computed {got[0]} (sign {'+' if got[1] == 1 else '-'}): "
           f"{'match' if got == (nn, s) else 'MISMATCH'}")
    pr("")
    pr("## Summary (seven landings, then the 19 control pairs)")
    table(rows, pr)
    pr("")
    pr("## DTO over the seven landings and the control")
    dto(rows, pr)
    pr("")
    pr("## DTO over the seven landings alone")
    dto(rows[:7], pr)
    open(os.path.join(HERE, "session149a_out.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def wide():
    out = []
    rows = []
    sink = []
    for n in range(1, 3001):
        if n % 300 == 0:
            S._fac.clear()
            S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, 1)
        if deepR and not deepD:
            dmin = min(distR[c] for c in deepR)
            for y in sorted(c for c in deepR if distR[c] == dmin):
                rows.append(read(n, 1, y, predR, sink.append, False))
    pr = out.append
    pr("# Session 149, wide at level 1: the 140 (base, landing) pairs of the 97 bases (session149a.py wide)")
    pr("")
    pr(f"{len(rows)} (base, landing) pairs; none left out (every member below 1.2 * 10^7, S(p) by direct search).")
    pr("")
    table(rows, pr)
    pr("")
    pr("## DTO, wide")
    dto(rows, pr)
    pr("")
    hits = [(r["n"], r["y"], r["a0"]) for r in rows if r["a0"]]
    pr(f"## A0, wide: pairs with a walk object on y's double tooth: {hits if hits else 'none'}")
    pr("")
    pr(f"SYM: {'holds at every pair' if all(r['sym'] for r in rows) else 'FALSE at ' + str([(r['n'], r['y']) for r in rows if not r['sym']])}")
    open(os.path.join(HERE, "session149a_wide.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    {"gate": gate, "wide": wide}[sys.argv[1]]()
