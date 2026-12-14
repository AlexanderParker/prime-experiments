"""Session 148: the shared centre 6y; F(y) read from the walk; witness sources; CR2, TT, FW, CW.

Landings: the seven out-of-window landings of S147 and, as control, the in-window nearest landings of the 14 gate
bases (S147). For each landing y = 3^v w (level v), N = 2 * 3^(v+1), F_v = N - 1:
- 6y factored; the odd primes of w; which divide a member of a column on a shortest walk to y (cap 400 walks): F_W.
- per walk: the return column x_r (the column before y), the member M of x_r that the entering divisor d divides,
  d (a member of y) and the other member p'; W2: 6 x_r mod d and mod p' (+-1 means forced order 6 or 3).
- per member p: W1a own base n in S(p); W1b level-v tower points on the walk carrying p (S147: none); W1c (flagged)
  walk columns x with x mod p in S(p); W1d (flagged) the cofactor column colof(M / d) as a base.
- band: p < F_v^3; teeth TT+ / TT-.
Every factorization complete (sympy factorint, no cap).
Usage: session148a.py gate -> session148a_out.txt ; wide -> session148a_wide.txt ; tt -> session148a_tt.txt
"""
import sys

from sympy import factorint, isprime

import session146a as S
from session147a import base_classes, tower_base, nearest, in_window, GATE

DIR = "C:/dev/clean/work/S/"
OUTSIDE = [(232, 192), (354, 612), (354, 1668), (2209, 1871130), (2628, 798), (2224, 1860), (1600, 688902)]


def Nv(v):
    return 2 * 3 ** (v + 1)


def teeth_plus(w, N):
    """(a, b, e) with w = abN + e(a + b), a, b >= 1."""
    out = []
    for a in range(1, w // N + 3):
        for b in range(a, (w + a) // (a * N - 1) + 3):
            for e in (1, -1):
                if a * b * N + e * (a + b) == w:
                    out.append((a, b, e))
    return out


def teeth_minus(w, N):
    """(a, b) with w = abN + (b - a), a, b >= 1."""
    out = []
    for a in range(1, w // N + 3):
        for b in range(1, (w + a) // (a * N - 1) + 3):
            if a * b * N + (b - a) == w:
                out.append((a, b))
    return out


def all_deep(m, N):
    return all(p % N in (1, N - 1) for p in factorint(m))


def fstr(m):
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factorint(m).items()))


def read_landing(n, k, y, distR, predR, pr):
    v = S.v3(y)
    N = Nv(v)
    w = y // 3 ** v
    Fv = N - 1
    walks = S.walks_to(predR, y, S.WALK_CAP)
    cols = sorted({x for wk in walks for x, _, _ in wk})
    walk_primes = set()
    for x in cols:
        for M in (6 * x - 1, 6 * x + 1):
            walk_primes |= set(S.fac(M)[i][0] for i in range(len(S.fac(M))))
    odd_w = sorted(q for q in factorint(w) if q != 2)
    FW = 1
    for q in odd_w:
        if q in walk_primes:
            FW *= q ** factorint(w)[q]
    Fy = N * FW
    pr(f"- landing y = {y} (n = {n}, k = {k}): level {v}, w = {w}, N = {N}, 6y = {fstr(6 * y)}; odd primes of w: "
       f"{odd_w if odd_w else 'none'}; on a walk member: {[q for q in odd_w if q in walk_primes]}; F_W = {FW}, "
       f"F(y) = {Fy}; {len(walks)} shortest walk(s), distance {len(walks[0]) - 1}")
    members = (6 * y - 1, 6 * y + 1)
    res = {}
    for p in members:
        band = p < Fv ** 3
        win = p < Fv ** 2
        if p == 6 * y + 1:
            tt = teeth_plus(w, N)
        else:
            tt = teeth_minus(w, N)
        plus, minus = base_classes(p, v)
        Sp = set(plus) | set(minus)
        w1a = n % p in Sp
        w1b = []
        for x in cols:
            if S.v3(x) >= v and x != y:
                b = tower_base(x, v)
                if b is not None and ((6 * x - 1) % p == 0 or (6 * x + 1) % p == 0):
                    w1b.append(x)
        w1c = [x for x in cols if x != y and x % p in Sp]
        res[p] = dict(band=band, win=win, tt=tt, w1a=w1a, w1b=w1b, w1c=w1c, Sp=Sp, prime=isprime(p),
                      deep=all_deep(p, N))
        pr(f"    member {p} = {fstr(p)}: all-deep {res[p]['deep']}; window (< {Fv ** 2}) {win}; band (< {Fv ** 3}) "
           f"{band}; F(y)^3 > p: {Fy ** 3 > p}; teeth {tt if tt else 'none'}; W1a own base {w1a}; W1b {w1b if w1b else 'none'}; "
           f"W1c walk columns in S(p): {w1c if w1c else 'none'}")
    wl = []
    for wk in walks:
        xr, _, _ = wk[-2]
        _, M, d = wk[-1]
        other = members[1] if d == members[0] else members[0]
        c = M // d
        cc = S.colof(c) if c % 6 in (1, 5) else None
        w1d_d = cc is not None and cc % d in res[d]["Sp"]
        w1d_o = cc is not None and cc % other in res[other]["Sp"]
        t_d = (6 * xr) % d
        t_o = (6 * xr) % other
        w2_o = t_o in (1, other - 1)
        for key, val in ((d, w1d_d), (other, w1d_o)):
            res[key].setdefault("w1d", False)
            res[key]["w1d"] |= val
        res[d].setdefault("landed", True)
        res[other].setdefault("w2other", False)
        res[other]["w2other"] |= w2_o
        wl.append(f"      walk {' -> '.join(str(x) for x, _, _ in wk)}: return column {xr}, M = {M} = {fstr(M)}, d = {d}, "
                  f"other member {other}; W2: 6x_r = {t_d} mod d ({'+-1, forced order 6 or 3' if t_d in (1, d - 1) else 'not +-1'}), "
                  f"6x_r = {t_o} mod {other} ({'+-1' if w2_o else 'not +-1'}); cofactor c = M/d = {c}"
                  + (f" = {fstr(c)}, column {cc}: in S(d) {w1d_d}, in S({other}) {w1d_o}" if c > 1 else ""))
    for s in wl:
        pr(s)
    # CW: each member has a named W1 base, lies in the band, and w is off its teeth
    cw = all((r["w1a"] or r["w1b"] or r["w1c"] or r.get("w1d", False)) and r["band"] and not r["tt"]
             for r in res.values())
    named = {p: (r["w1a"] or bool(r["w1b"]) or bool(r["w1c"]) or r.get("w1d", False)) for p, r in res.items()}
    fw = all(q in walk_primes for q in odd_w)
    return dict(v=v, w=w, cw=cw, named=named, band={p: r["band"] for p, r in res.items()}, fw=fw, FW=FW, Fy=Fy,
                landed=[p for p in members if res[p].get("landed")])


def gate():
    out = []

    def pr(s):
        out.append(s)

    pr("# Session 148: the shared centre read from the walk (session148a.py gate)")
    pr("")
    pr("Every factorization complete (sympy factorint, no cap). W1c and W1d are flagged changes of reading.")
    rows = []
    pr("")
    pr("## The seven landings outside their own window")
    for n, y in OUTSIDE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, 1)
        r = read_landing(n, 1, y, distR, predR, pr)
        rows.append(("outside", n, 1, y, r))
    pr("")
    pr("## Control: the in-window nearest landings of the 14 gate bases")
    for n, k in GATE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, k)
        dmin = min(distR[c] for c in deepR)
        for y in sorted(c for c in deepR if distR[c] == dmin):
            if in_window(y):
                r = read_landing(n, k, y, distR, predR, pr)
                rows.append(("control", n, k, y, r))
    pr("")
    pr("## Summary")
    pr("| set | n | k | y | v | F_W | members in band | landed member(s) d | named W1 base: p- , p+ | FW | CW |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|")
    for kind, n, k, y, r in rows:
        pm, pp = 6 * y - 1, 6 * y + 1
        pr(f"| {kind} | {n} | {k} | {y} | {r['v']} | {r['FW']} | {r['band'][pm]}, {r['band'][pp]} | {r['landed']} | "
           f"{r['named'][pm]}, {r['named'][pp]} | {'holds' if r['fw'] else 'FALSE'} | {'holds' if r['cw'] else 'FALSE'} |")
    open(DIR + "session148a_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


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
                r = read_landing(n, 1, y, distR, predR, sink.append)
                rows.append((n, y, r))
    cwh = sum(1 for _, _, r in rows if r["cw"])
    fwh = sum(1 for _, _, r in rows if r["fw"])
    nb_second = [(n, y) for n, y, r in rows
                 if not all(r["named"][p] for p in (6 * y - 1, 6 * y + 1))]
    out.append("# Session 148, wide at level 1: the nearest landings of the 97 bases (session148a.py wide)")
    out.append("")
    out.append(f"{len(rows)} (base, landing) pairs. CW holds at {cwh}, FALSE at {len(rows) - cwh}. FW holds at {fwh}, "
               f"FALSE at {len(rows) - fwh}. Pairs with a member that has no named W1 base: {len(nb_second)}.")
    out.append("")
    out.append("| n | y | v | members in band (p-, p+) | named W1 base (p-, p+) | landed d | FW | CW |")
    out.append("|---|---|---|---|---|---|---|---|")
    for n, y, r in rows:
        pm, pp = 6 * y - 1, 6 * y + 1
        out.append(f"| {n} | {y} | {r['v']} | {r['band'][pm]}, {r['band'][pp]} | {r['named'][pm]}, {r['named'][pp]} | "
                   f"{r['landed']} | {'holds' if r['fw'] else 'FALSE'} | {'holds' if r['cw'] else 'FALSE'} |")
    open(DIR + "session148a_wide.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    import os, tempfile
    open(os.path.join(tempfile.gettempdir(), "s148_wide_detail.txt"), "w", encoding="utf-8").write("\n".join(sink) + "\n")


def tt():
    out = ["# Session 148: TT and CR2 over the band (session148a.py tt)", ""]
    for v, ymax in ((1, 818), (2, 24812)):
        N = Nv(v)
        Fv = N - 1
        checked = exc = comp = two = 0
        excl = []
        for y in range(3 ** v, ymax + 1, 3 ** v):
            if S.v3(y) != v:
                continue
            w = y // 3 ** v
            for p, teeth in ((6 * y + 1, teeth_plus), (6 * y - 1, teeth_minus)):
                if p >= Fv ** 3 or not all_deep(p, N):
                    continue
                checked += 1
                pr_ = isprime(p)
                t = teeth(w, N)
                if not pr_:
                    comp += 1
                    if sum(factorint(p).values()) == 2:
                        two += 1
                if pr_ == bool(t):
                    exc += 1
                    excl.append((y, p, t))
        out.append(f"- level {v}: band p < F_{v}^3 = {Fv ** 3}; all-deep members checked {checked}; composite {comp}, "
                   f"of which with exactly two prime factors {two} (CR2); TT exceptions {exc}"
                   + (f": {excl}" if excl else ""))
    out.append("")
    out.append("Composite all-deep members in the band, in full (y, member, split, teeth):")
    for v, ymax in ((1, 818), (2, 24812)):
        N = Nv(v)
        Fv = N - 1
        for y in range(3 ** v, ymax + 1, 3 ** v):
            if S.v3(y) != v:
                continue
            w = y // 3 ** v
            for p, teeth in ((6 * y - 1, teeth_minus), (6 * y + 1, teeth_plus)):
                if p < Fv ** 3 and all_deep(p, N) and not isprime(p):
                    out.append(f"  level {v}: y = {y}, w = {w}, {p} = {fstr(p)}, teeth {teeth(w, N)}")
    open(DIR + "session148a_tt.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    {"gate": gate, "wide": wide, "tt": tt}[sys.argv[1]]()
