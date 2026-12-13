"""Session 144, the test DP: is a missing deep end carried up the tower?

DP: if R_k(n) holds no twin column of level >= k, then R_(k+1)(n) holds no twin column of level >= k + 1.
Gate: the 12 bases with no deep end in R_1(n) (session 143), read at k + 1 = 2. Refuted by one with a twin column
of level >= 2 in R_2(n).

R_k(n): breadth-first walk on |x| classes from the leg column m_k = T^k(6n) / 6. From a class c, every divisor
d > 1 of 6c - 1 and of 6c + 1 gives the class of d (d = 6c' -+ 1). A twin column is not expanded (sink_closed, K96).
Signed columns = 2 * classes + 1 (the pairs +-c and the column 0). Every factorization complete (sympy factorint,
no cap). Bound: BOUND seconds of wall time per base, checked after each class; bases one after another in increasing
order.
"""
import sys
import time
from collections import deque

from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session144a_out.txt"
BOUND = 300.0
GATE = [23, 69, 184, 377, 422, 550, 630, 737, 856, 1078, 2353, 2675]

_fac = {}
_prime = {}


def fac(m):
    m = abs(m)
    if m not in _fac:
        _fac[m] = tuple(sorted(factorint(m).items()))
    return _fac[m]


def prime(m):
    m = abs(m)
    if m not in _prime:
        _prime[m] = isprime(m)
    return _prime[m]


def tc(x):
    return x * x * x - 3 * x


def v3(c):
    if c == 0:
        return 99
    v = 0
    while c % 3 == 0:
        c //= 3
        v += 1
    return v


def Fv(v):
    return 2 * 3 ** (v + 1) - 1


def colof(d):
    return (d + 1) // 6 if d % 6 == 5 else (d - 1) // 6


def is_twin(c):
    return c >= 1 and prime(6 * c - 1) and prime(6 * c + 1)


def divisors(m):
    ds = [1]
    for p, e in fac(m):
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return [d for d in ds if d > 1]


def fstr(m):
    m = abs(m)
    if m == 1:
        return "1"
    f = fac(m)
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in f)


def walk(c0, bound):
    """Breadth-first walk from c0. Returns (par, complete, elapsed)."""
    t0 = time.time()
    par = {c0: None}
    dq = deque([c0])
    complete = True
    while dq:
        if time.time() - t0 > bound:
            complete = False
            break
        c = dq.popleft()
        if c != c0 and is_twin(c):
            continue
        for m in (6 * c - 1, 6 * c + 1):
            for d in divisors(m):
                c2 = colof(d)
                if c2 not in par:
                    par[c2] = (c, d)
                    dq.append(c2)
    return par, complete, time.time() - t0, len(dq)


def path_to(par, c):
    st = []
    while par[c] is not None:
        p, d = par[c]
        st.append((p, d, c))
        c = p
    return st[::-1]


def leg_column(n, k):
    Y = 6 * n
    for _ in range(k):
        Y = tc(Y)
    return Y // 6


def read(n, k, bound, pr, list_twins):
    _fac.clear()
    _prime.clear()
    c0 = leg_column(n, k)
    par, complete, el, left = walk(c0, bound)
    twins = sorted(c for c in par if is_twin(c))
    deep = [c for c in twins if v3(c) >= k]
    pr(f"### (n, k) = ({n}, {k})")
    pr(f"leg column m_{k} = {c0} (level {v3(c0)}); legs {6 * c0 - 1} = {fstr(6 * c0 - 1)}, "
       f"{6 * c0 + 1} = {fstr(6 * c0 + 1)}")
    pr(f"tree complete: {complete}; classes reached: {len(par)}; signed columns: {2 * len(par) + 1}; "
       f"classes still queued at the stop: {left}; time {el:.1f} s")
    pr(f"twin columns found: {len(twins)}; of level >= {k}: {len(deep)}")
    if list_twins:
        pr("twin columns found (column: level): " + ", ".join(f"{c}: {v3(c)}" for c in twins))
    for c in deep:
        v = v3(c)
        w = 6 * c + 1 < Fv(v) ** 2
        pr(f"- deep end: column {c}, level {v}, members ({6 * c - 1}, {6 * c + 1}), own window: {'yes' if w else 'no'} "
           f"(F_{v}^2 = {Fv(v) ** 2}), distance {len(path_to(par, c))}")
    first = None
    if deep:
        # breadth-first discovery order = order of insertion into par
        order = {c: i for i, c in enumerate(par)}
        first = min(deep, key=lambda c: order[c])
        st = path_to(par, first)
        comp = any(not prime(d) for _, d, _ in st)
        det = any(v3(x) < k for _, _, x in st[:-1])
        kind = " and ".join(([("composite")] if comp else []) + (["detour"] if det else [])) or "prime path, levels >= k"
        pr(f"first deep end found (breadth-first): column {first}; kind: {kind}; witness path from the leg column:")
        prev = c0
        for p, d, x in st:
            pr(f"  from column {p}: members {6 * p - 1} = {fstr(6 * p - 1)}, {6 * p + 1} = {fstr(6 * p + 1)}")
            pr(f"    divisor {d}{'' if prime(d) else ' = ' + fstr(d)} -> column {x} (level {v3(x)}), members "
               f"{6 * x - 1} = {fstr(6 * x - 1)}, {6 * x + 1} = {fstr(6 * x + 1)}")
    pr("")
    return dict(n=n, k=k, complete=complete, classes=len(par), twins=len(twins), deep=deep, first=first,
                kind=(kind if deep else "-"), time=el)


def main():
    out = []

    def pr(s):
        out.append(s)
        open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")

    pr("# Session 144, the test DP (session144a.py)")
    pr("")
    pr(f"Bound per base: {BOUND:.0f} s of wall time, checked after each class. Classes = |x| classes (x != 0); "
       "signed columns = 2 * classes + 1. Every factorization complete (sympy factorint, no cap).")
    pr("")
    pr("## Gate: the level-1 trees (session 143: 8 classes at n = 23, 12 at n = 69, no deep end at any of the 12)")
    g1 = []
    for n in GATE:
        r = read(n, 1, BOUND, pr, True)
        g1.append(r)
        print(f"level 1 n={n} classes={r['classes']} deep={len(r['deep'])}", file=sys.stderr, flush=True)
    pr("## DP at k + 1 = 2, the 12 bases in increasing order")
    res = []
    for n in GATE:
        r = read(n, 2, BOUND, pr, True)
        res.append(r)
        print(f"level 2 n={n} complete={r['complete']} classes={r['classes']} deep={len(r['deep'])} "
              f"t={r['time']:.0f}", file=sys.stderr, flush=True)
    pr("## Summary")
    pr("| n | R_1(n): classes, deep ends | R_2(n) complete | classes | signed columns | twin columns | of level >= 2 | first deep end | kind | DP at n |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    for a, r in zip(g1, res):
        dp = "refuted" if r["deep"] else ("holds (tree complete)" if r["complete"] else "undecided (cut at the bound)")
        pr(f"| {r['n']} | {a['classes']}, {len(a['deep'])} | {r['complete']} | {r['classes']} | {2 * r['classes'] + 1} | "
           f"{r['twins']} | {len(r['deep'])} | {r['first'] if r['first'] is not None else '-'} | {r['kind']} | {dp} |")


if __name__ == "__main__":
    main()
