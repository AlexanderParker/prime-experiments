"""Session 143, the first test FT: is the keep tree complete for deep ends?

The full reach tree R_k(n) of the leg column m_k = T^k(6n) / 6 (creach, K66), on columns c >= 0 (the pair +-c):
from c, for every divisor d > 1 of 6c - 1 or of 6c + 1, step to the column c' of d (d = 6c' -+ 1).
A twin column: c >= 1 with 6c - 1 and 6c + 1 prime; its level v_3(c).
deepSink n k: R_k(n) holds a twin column of level >= k. keepSink n k: as in session 141/142 (prime rows, kept steps
to primes of depth >= k, a prime leg is its own row).
FT: deepSink n k implies keepSink n k. Refuted by one tree with deepSink and not keepSink.
Trees in hand: (34, 1), (2600, 1), (n, 2) for n = 1, 2, 7, 8, 9, 11. Wide check: level 1, every n <= 3000 without
keepSink. Every factorization complete (sympy factorint, no cap).
"""
import sys
import time
from collections import deque
from functools import lru_cache

from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session143b_out.txt"
NMAX = 3000


def Fk(k):
    return 6 * 3 ** k - 1


def depth(a):
    assert abs(a) != 1
    m = a * a - 1
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def v3(c):
    v = 0
    while c % 3 == 0:
        c //= 3
        v += 1
    return v


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


def tc(x):
    return x * x * x - 3 * x


@lru_cache(maxsize=None)
def fac(n):
    return tuple(sorted(factorint(abs(n)).items()))


@lru_cache(maxsize=None)
def prime(n):
    return isprime(abs(n))


def legs(n, k):
    Y = 6 * n
    for _ in range(k):
        Y = tc(Y)
    return Y - 1, Y + 1


# ---------------- the keep tree (as in session142b.py) ----------------
def twin_p(p):
    return prime(slot(p))


def kept_gears(p, k):
    return [q for q, _ in fac(slot(p)) if q >= 5 and depth(q) >= k]


def keep_sink(n, k):
    Lm, Lp = legs(n, k)
    if prime(Lm) and prime(Lp):
        return True
    rows = [q for L in (Lm, Lp) for q, _ in fac(L) if q >= 5]
    seen = set()
    stack = list(rows)
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if twin_p(p):
            return True
        stack.extend(kept_gears(p, k))
    return False


# ---------------- the full reach tree ----------------
def divisors(n):
    ds = [1]
    for p, e in fac(n):
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return [d for d in ds if d > 1]


def colof(d):
    return (d + 1) // 6 if d % 6 == 5 else (d - 1) // 6


def is_twin(c):
    return c >= 1 and prime(6 * c - 1) and prime(6 * c + 1)


def reach_tree(c0):
    """BFS over the full reach tree from column c0. Returns parent dict: c -> (parent c, divisor d)."""
    par = {c0: None}
    dq = deque([c0])
    while dq:
        c = dq.popleft()
        if c == 0 or (c != c0 and is_twin(c)):
            continue  # a twin column reaches only itself, its mirror and 0 (K96 sink_closed)
        for m in (6 * c - 1, 6 * c + 1):
            for d in divisors(m):
                c2 = colof(d)
                if c2 not in par:
                    par[c2] = (c, d)
                    dq.append(c2)
    return par


def path_to(par, c):
    steps = []
    while par[c] is not None:
        p, d = par[c]
        steps.append((p, d, c))
        c = p
    return steps[::-1]


def fstr(m):
    f = fac(m)
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in f) if f else str(m)


def read_tree(n, k, pr, full_list):
    t0 = time.time()
    Lm, Lp = legs(n, k)
    c0 = (Lp) // 6
    par = reach_tree(c0)
    twins = sorted(c for c in par if is_twin(c))
    deep = [c for c in twins if v3(c) >= k]
    ks = keep_sink(n, k)
    pr(f"### (n, k) = ({n}, {k}): legs {Lm} = {fstr(Lm)}, {Lp} = {fstr(Lp)}")
    pr(f"columns in R_k(n): {len(par)}; twin columns: {len(twins)}; of level >= k: {len(deep)}; "
       f"keepSink: {ks}; largest twin column: {twins[-1] if twins else 'none'}; time {time.time() - t0:.1f} s")
    if full_list:
        pr("twin columns (column, members, level, own window): " + ", ".join(
            f"{c} ({6 * c - 1}, {6 * c + 1}) L{v3(c)}{' W' if 6 * c + 1 < Fk(v3(c)) ** 2 else ''}" for c in twins))
    kinds = []
    for c in deep:
        st = path_to(par, c)
        comp = any(not prime(d) for _, d, _ in st)
        det = any(v3(x) < k for _, _, x in st[:-1])
        kind = ("composite" if comp else "") + (" detour" if det else "")
        kinds.append(kind.strip() or "prime-kept")
        desc = " -> ".join(f"[{d}{'' if prime(d) else ' = ' + fstr(d)}] col {x} (L{v3(x)})" for _, d, x in st)
        pr(f"- level-{v3(c)} twin column {c} ({6 * c - 1}, {6 * c + 1}): {kind.strip() or 'prime-kept'}; "
           f"path from the leg column {c0}: {desc}")
    pr("")
    return ks, deep, kinds, len(par), twins


def main():
    out = []
    pr = out.append
    pr("# Session 143, FT: is the keep tree complete for deep ends? (session143b.py)")
    pr("")
    pr("Per tree: the full reach tree R_k(n) of the leg column; every twin column of level >= k with a shortest path")
    pr("(each step: [divisor d] then the column of d with its level); 'composite' if a step goes to a composite")
    pr("divisor, 'detour' if a column of level < k lies on the path before its end. W marks a twin column in its own")
    pr("window (members below F_v^2, v its level).")
    pr("")
    pr("## The eight trees in hand without keepSink")
    breaks = []
    for (n, k) in [(34, 1), (2600, 1), (1, 2), (2, 2), (7, 2), (8, 2), (9, 2), (11, 2)]:
        ks, deep, kinds, sz, tw = read_tree(n, k, pr, True)
        if deep and not ks:
            breaks.append((n, k, len(deep), kinds))
        print(f"tree ({n},{k}) done: size {sz}, deep {len(deep)}", file=sys.stderr, flush=True)
    pr("FT on the trees in hand: breaking trees (n, k, deep twin columns, kinds): "
       + ("; ".join(f"({n}, {k}): {c}, {sorted(set(kd))}" for n, k, c, kd in breaks) or "none"))
    pr("")
    pr("## Wide check: level 1, n = 1..3000, every base without keepSink at level 1")
    nok = [n for n in range(1, NMAX + 1) if not keep_sink(n, 1)]
    pr(f"bases without keepSink at level 1: {len(nok)}")
    pr("")
    wb = []
    allkinds = {}
    endrows = []
    for n in nok:
        ks, deep, kinds, sz, tw = read_tree(n, 1, pr, False)
        if deep and not ks:
            wb.append(n)
            for kd in kinds:
                allkinds[kd] = allkinds.get(kd, 0) + 1
        endrows.append((n, sz, deep))
    pr("## Summary of the wide check")
    pr(f"bases without keepSink: {len(nok)}; with a twin column of level >= 1 in R_1(n): {len(wb)}")
    pr("breaking bases: " + (", ".join(str(n) for n in wb) or "none"))
    pr("| kind of shortest path to a deep twin column | paths |")
    pr("|---|---|")
    for kd in sorted(allkinds):
        pr(f"| {kd} | {allkinds[kd]} |")
    pr("bases without keepSink and without a deep twin column in R_1(n): "
       + (", ".join(str(n) for n in nok if n not in wb) or "none"))
    pr("")
    pr("## The deep ends of the wide check by level, and whether they lie in their own window")
    pr("| n | columns in R_1(n) | twin columns of level >= 1 (column: level, W = own window) |")
    pr("|---|---|---|")
    lv = {}
    inw = outw = 0
    for n, sz, deep in endrows:
        cells = []
        for c in deep:
            w = 6 * c + 1 < Fk(v3(c)) ** 2
            inw += w
            outw += (not w)
            lv[v3(c)] = lv.get(v3(c), 0) + 1
            cells.append(f"{c}: L{v3(c)}{' W' if w else ''}")
        pr(f"| {n} | {sz} | {', '.join(cells) or 'none'} |")
    pr(f"deep ends (base, column) in their own window: {inw}; outside: {outw}")
    pr("| level of the deep end | (base, column) pairs |")
    pr("|---|---|")
    for v in sorted(lv):
        pr(f"| {v} | {lv[v]} |")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
