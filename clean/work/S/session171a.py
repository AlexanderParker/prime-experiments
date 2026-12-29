"""Session 171, script a: the side bound B(L) of one leg member, and statement (b).

Own walk, on numbers (law PW): D = closure of a start set under (i) d -> every divisor > 1 of d and
(ii) d -> psi(d) = d + 2 (d = 5 mod 6), d - 2 (d = 1 mod 6), the other member of the column of d.
The tree's columns are {col(d) : d in D}, col(d) = (d +- 1)/6. B = least c >= 1 not a column of D.

Modes:
  gate   : the gate trees (session 145 and the manager's level-3 rows), in this code
  sides  : the seven trees where LA applies, both sides: webs W(L/q) per prime q of L (SL1), the prime webs (SL2),
           SL3; PW checked against the session 145 class walk where the side has at most PWMAX classes;
           then the level-3 trees (1,3), (2,3), (7,3) and their sides
  wide   : level 1, bases 1..3000, every composite side: SL1, SL2 (file session171a_wide.txt)
  l4 n   : level 4 at base n, bounded walk (smallest number first, time cap, classes cap, numbers above 10^30
           factored to the limit 10^6 only): a subset of R_4(n), so its bound is a lower bound on B_4(n)
Every factorization below 10^30 is complete (sympy factorint, no cap).
"""
import heapq
import math
import sys
import time
from collections import deque

from sympy import factorint, isprime

DIR = "C:/dev/clean/work/S/"
BIG = 10 ** 30
LIMIT = 10 ** 6
PWMAX = 400000

_fc = {}
stats = {"capped": 0}
capped_mode = [False]


def tc(x):
    return x * x * x - 3 * x


def leg_col(n, k):
    y = 6 * n
    for _ in range(k):
        y = tc(y)
    return y // 6


def colof(d):
    return (d + 1) // 6 if d % 6 == 5 else (d - 1) // 6


def psi(d):
    return d + 2 if d % 6 == 5 else d - 2


def fac(m):
    f = _fc.get(m)
    if f is not None:
        return f
    if capped_mode[0] and m > BIG:
        f = factorint(m, limit=LIMIT)
        if any(not isprime(p) for p in f):
            stats["capped"] += 1
    else:
        f = factorint(m)
    f = tuple(f.items())
    if m > 10 ** 12:
        _fc[m] = f
    return f


def divisors(m):
    ds = [1]
    for p, e in fac(m):
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return ds[1:]


def fstr(m):
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(fac(m)))


def closure(starts, tcap=None, ccap=None, smallest_first=False):
    """Numbers closed under divisors and psi. Returns (set of columns, complete, seconds)."""
    t0 = time.time()
    seen = set()
    cols = set()
    if smallest_first:
        q = []
        push = lambda d: heapq.heappush(q, d)
        pop = lambda: heapq.heappop(q)
    else:
        q = deque()
        push = q.append
        pop = q.popleft
    for d in starts:
        if d > 1 and d not in seen:
            seen.add(d)
            cols.add(colof(d))
            push(d)
    complete = True
    while q:
        if (tcap and time.time() - t0 > tcap) or (ccap and len(cols) > ccap):
            complete = False
            break
        d = pop()
        new = [psi(d)] + divisors(d)
        for x in new:
            if x > 1 and x not in seen:
                seen.add(x)
                cols.add(colof(x))
                push(x)
    return cols, complete, time.time() - t0


def bound(cols):
    c = 1
    while c in cols:
        c += 1
    return c


def proper_max(L):
    return [L // p for p, _ in fac(L)]


def tk(k):
    j = 1
    while not (isprime(6 * 3 ** k * j - 1) and isprime(6 * 3 ** k * j + 1)):
        j += 1
    return 3 ** k * j


def out_writer(name):
    out = []

    def pr(s=""):
        out.append(s)
        open(DIR + name, "w", encoding="utf-8").write("\n".join(out) + "\n")
        print(s, file=sys.stderr, flush=True)
    return pr


def tree(n, k, **kw):
    c0 = leg_col(n, k)
    cols, comp, el = closure([6 * c0 - 1, 6 * c0 + 1], **kw)
    return c0, cols, comp, el


def gate():
    pr = out_writer("session171a_gate.txt")
    pr("# Session 171, gate (session171a.py gate): own walk on numbers, every factorization complete (no cap)")
    pr()
    pr("t_k: " + ", ".join(f"t_{k} = {tk(k)}" for k in range(1, 5)))
    pr()
    pr("| n | k | classes | complete | B | record (classes, B) | match | seconds | twin columns of level >= k below B |")
    pr("|---|---|---|---|---|---|---|---|---|")
    rec = {(23, 1): (8, 2), (34, 1): (24, 10), (23, 2): (6175, 389), (69, 2): (21792, 1536), (7, 2): (149, 23),
           (1, 3): (9626, 542), (2, 3): (4662, 327), (7, 3): (230049, 9956)}
    for (n, k), (rc, rb) in rec.items():
        _fc.clear()
        c0, cols, comp, el = tree(n, k)
        B = bound(cols)
        deep = [c for c in range(1, B) if c % 3 ** k == 0 and isprime(6 * c - 1) and isprime(6 * c + 1)]
        pr(f"| {n} | {k} | {len(cols)} | {comp} | {B} | ({rc}, {rb}) | {len(cols) == rc and B == rb} | {el:.0f} | "
           f"{', '.join(map(str, deep)) if deep else '-'} |")
        del cols


def side_read(pr, n, k, L, sname, Btree, s145):
    """One side: L composite. Webs per maximal divisor, prime webs, SL1, SL2, SL3, PW check."""
    _fc.clear()
    primes = [p for p, _ in sorted(fac(L))]
    Om = sum(e for _, e in fac(L))
    cols, comp, el = closure(proper_max(L))
    B = bound(cols)
    nR = len(cols)
    row = dict(n=n, k=k, side=sname, omega=len(primes), Omega=Om, classes=nR, B=B, complete=comp, sec=el)
    # PW check against the session 145 class walk
    if s145 is not None and nR <= PWMAX:
        s145._fac.clear()
        s145._prime.clear()
        par, c2 = s145.side_tree(L, 3000.0)
        row["PW"] = "0 exceptions" if set(par) == cols else f"{len(set(par) ^ cols)} exceptions"
        del par
        s145._fac.clear()
        s145._prime.clear()
    else:
        row["PW"] = "not run (classes above cap)" if s145 is not None else "-"
    keep = set(c for c in cols if c <= B + 1)
    # webs of the maximal divisors
    webs = []
    for q in primes:
        w, cw, ew = closure([L // q])
        Bw = bound(w)
        webs.append((q, L // q, len(w), Bw, set(c for c in w if c < B)))
        del w
    qmin = primes[0]
    Btop = [x for x in webs if x[0] == qmin][0][3]
    row["SL1"] = "single web" if len(primes) == 1 else ("holds" if Btop == B else "FALSE")
    # prime webs
    if Om >= 3:
        pw, _, _ = closure(primes)
        Bp = bound(pw)
        below = [c for c in range(1, B) if c not in pw]
        row["SL2"] = "holds" if Bp == B else "FALSE"
        row["Bprime"] = Bp
        row["prime_miss"] = len(below)
        del pw
    else:
        row["SL2"] = "hypothesis fails (Omega = 2)"
        row["Bprime"] = "-"
        row["prime_miss"] = "-"
    row["SL3"] = B * math.log(B) / nR if nR else float("nan")
    # carriers below B: how many columns lie in exactly one web, and in no top web
    only = {x[0]: 0 for x in webs}
    not_top = 0
    for c in range(1, B):
        hold = [x[0] for x in webs if c in x[4]]
        if len(hold) == 1:
            only[hold[0]] += 1
        if qmin not in hold:
            not_top += 1
    pr(f"### ({n}, {k}) side {sname}: L = {L if L < 10 ** 40 else str(L)[:12] + '...'} ({len(str(L))} digits) = "
       f"{fstr(L)}")
    pr(f"side tree: {nR} classes, complete {comp}, B = {B} (whole tree B = {Btree}), {el:.0f} s; PW {row['PW']}")
    pr("| prime q of L | L/q (digits) | web classes | web B | columns below B(L) held by this web only |")
    pr("|---|---|---|---|---|")
    for q, d, nw, Bw, _ in webs:
        pr(f"| {q} | {len(str(d))} | {nw} | {Bw} | {only[q]} |")
    pr(f"SL1 (top web q_min = {qmin}, B = {Btop}): {row['SL1']}; columns below B(L) outside the top web: {not_top}")
    pr(f"SL2 (prime webs): {row['SL2']}; B of the prime webs {row['Bprime']}; columns below B(L) missing from them: "
       f"{row['prime_miss']}")
    pr(f"SL3: B ln B / |R| = {row['SL3']:.3f}")
    pr()
    del cols, keep, webs
    return row


def sides():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s145", DIR + "session145a.py")
    s145 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s145)
    pr = out_writer("session171a_sides.txt")
    pr("# Session 171, the side bound (session171a.py sides). Every factorization complete (no cap).")
    pr()
    rows = []
    trees = [(2600, 1), (2, 2), (23, 2), (69, 2), (184, 2), (377, 2), (422, 2), (1, 3), (2, 3), (7, 3)]
    Brec = {(2600, 1): 35, (2, 2): 13, (23, 2): 389, (69, 2): 1536, (184, 2): 15652, (377, 2): 37330,
            (422, 2): 23061, (1, 3): 542, (2, 3): 327, (7, 3): 9956}
    for n, k in trees:
        c0 = leg_col(n, k)
        for sname, L in (("-", 6 * c0 - 1), ("+", 6 * c0 + 1)):
            if isprime(L):
                pr(f"### ({n}, {k}) side {sname}: the leg member is prime ({len(str(L))} digits); no side tree")
                pr()
                continue
            rows.append(side_read(pr, n, k, L, sname, Brec[(n, k)], s145))
    pr("## Summary")
    pr("| n | k | side | omega | Omega | classes | complete | B | SL1 | SL2 | B prime webs | SL3 | PW |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pr(f"| {r['n']} | {r['k']} | {r['side']} | {r['omega']} | {r['Omega']} | {r['classes']} | {r['complete']} | "
           f"{r['B']} | {r['SL1']} | {r['SL2']} | {r['Bprime']} | {r['SL3']:.3f} | {r['PW']} |")


def wide():
    pr = out_writer("session171a_wide.txt")
    pr("# Session 171, wide check at level 1, bases 1..3000, every composite side (session171a.py wide)")
    pr()
    pr("| n | side | omega | Omega | classes | B | top web B | SL1 | prime webs B | SL2 |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    tally = {}
    for n in range(1, 3001):
        c0 = leg_col(n, 1)
        for sname, L in (("-", 6 * c0 - 1), ("+", 6 * c0 + 1)):
            if isprime(L):
                continue
            _fc.clear()
            primes = [p for p, _ in sorted(fac(L))]
            Om = sum(e for _, e in fac(L))
            cols, _, _ = closure(proper_max(L))
            B = bound(cols)
            if len(primes) >= 2:
                w, _, _ = closure([L // primes[0]])
                Bt = bound(w)
                s1 = "holds" if Bt == B else "FALSE"
            else:
                Bt, s1 = "-", "single web"
            if Om >= 3:
                pw, _, _ = closure(primes)
                Bp = bound(pw)
                s2 = "holds" if Bp == B else "FALSE"
            else:
                Bp, s2 = "-", "Omega = 2"
            tally[("SL1", s1)] = tally.get(("SL1", s1), 0) + 1
            tally[("SL2", s2)] = tally.get(("SL2", s2), 0) + 1
            pr(f"| {n} | {sname} | {len(primes)} | {Om} | {len(cols)} | {B} | {Bt} | {s1} | {Bp} | {s2} |")
    pr()
    pr("Tally: " + "; ".join(f"{a} {b}: {c}" for (a, b), c in sorted(tally.items())))


def level4(n):
    pr = out_writer(f"session171a_l4_{n}.txt")
    capped_mode[0] = True
    tcap, ccap = 900, 2500000
    c0 = leg_col(n, 4)
    t4 = tk(4)
    pr(f"# Session 171, level 4 at base {n} (session171a.py l4 {n}): bounded walk, smallest number first")
    pr(f"leg column m_4 = {str(c0)[:20]}... ({len(str(c0))} digits); t_4 = {t4}")
    pr(f"caps: {tcap} s, {ccap} classes; numbers above 10^30 factored to the limit {LIMIT} only (a subset of R_4)")
    cols, comp, el = closure([6 * c0 - 1, 6 * c0 + 1], tcap=tcap, ccap=ccap, smallest_first=True)
    B = bound(cols)
    pr(f"walk complete: {comp}; classes {len(cols)}; {el:.0f} s; numbers with a capped factorization: "
       f"{stats['capped']}")
    pr(f"lower bound: B_4({n}) >= {B}; against t_4 = {t4}: {'B_4 > t_4' if B > t4 else 'inconclusive'}")
    deep = [c for c in range(1, B) if c % 81 == 0 and isprime(6 * c - 1) and isprime(6 * c + 1)]
    pr(f"twin columns of level >= 4 below the lower bound: {', '.join(map(str, deep)) if deep else 'none'}")
    miss = [c for c in range(1, 3001) if c not in cols][:20]
    pr(f"first missed columns below 3000: {', '.join(map(str, miss))}")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "gate":
        gate()
    elif m == "sides":
        sides()
    elif m == "wide":
        wide()
    elif m == "l4":
        level4(int(sys.argv[2]))
