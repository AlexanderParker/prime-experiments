"""Session 145, the covering bound B_k(n) of the full reach tree R_k(n).

B_k(n): the least c >= 1 such that the column c (and -c) is not in R_k(n).
R_k(n): breadth-first walk on |x| classes from the leg column m_k = T^k(6n) / 6. From a class c, every divisor
d > 1 of 6c - 1 and of 6c + 1 gives the class of d (d = 6c' -+ 1). A twin column is not expanded (it carries only
itself). Every factorization complete (sympy factorint, no cap).

Side trees (law LA): R^- is the walk from the classes of the proper divisors d (1 < d < L) of the left leg member
L = 6m - 1, R^+ the same for 6m + 1. R_k(n) = {m} with R^- and R^+.

Checks: M1 (no member of R divisible by a member of B; each c < B has a carrier x != c in R), M3 (every proper
factor of a member of B has its column in R), M4 (first layer of level >= k; every column of level < k carried by a
member that divides neither leg).

Usage: session145a.py gate   -> session145a_out.txt, session145a_carriers.txt
       session145a.py wide   -> session145a_wide.txt (level 1, bases 1..3000)
"""
import sys
import time
from collections import deque

from sympy import factorint, isprime

DIR = "C:/dev/clean/work/S/"
BOUND = 1200.0
GATE1 = [23, 69, 184, 377, 422, 550, 630, 737, 856, 1078, 2353, 2675, 34, 2600]
GATE2 = [1, 2, 7, 8, 9, 11, 23, 69, 184, 377, 422]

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


def walk(starts, bound, root=None):
    """Breadth-first walk. starts: list of (class, parent, divisor). Returns par, dist, complete, time."""
    t0 = time.time()
    par = {}
    dist = {}
    dq = deque()
    for c, p, d in starts:
        if c not in par:
            par[c] = (p, d)
            dist[c] = 0 if p is None else 1
            dq.append(c)
    complete = True
    while dq:
        if time.time() - t0 > bound:
            complete = False
            break
        c = dq.popleft()
        if c != root and is_twin(c):
            continue
        for m in (6 * c - 1, 6 * c + 1):
            for d in divisors(m):
                c2 = colof(d)
                if c2 not in par:
                    par[c2] = (c, d)
                    dist[c2] = dist[c] + 1
                    dq.append(c2)
    return par, dist, complete, time.time() - t0


def bound_of(par):
    c = 1
    while c in par:
        c += 1
    return c


def leg_column(n, k):
    Y = 6 * n
    for _ in range(k):
        Y = tc(Y)
    return Y // 6


def colstr(c):
    return f"column {c} (level {v3(c)}): {6 * c - 1} = {fstr(6 * c - 1)}, {6 * c + 1} = {fstr(6 * c + 1)}"


def side_tree(L, bound):
    if prime(L):
        return None, None
    starts = [(colof(d), "leg", d) for d in divisors(L) if d < L]
    par, _, comp, _ = walk(starts, bound)
    return par, comp


def read(n, k, bound, pr, carr, detail=True):
    c0 = leg_column(n, k)
    Lm, Lp = 6 * c0 - 1, 6 * c0 + 1
    par, dist, complete, el = walk([(c0, None, None)], bound, root=c0)
    B = bound_of(par)
    res = dict(n=n, k=k, complete=complete, classes=len(par), B=B, time=el)
    # miss kind at B
    mB = (6 * B - 1, 6 * B + 1)
    kind = "prime" if (prime(mB[0]) or prime(mB[1])) else "product"
    if prime(mB[0]) and prime(mB[1]):
        kind = "prime (twin column)"
    res["kind"] = kind
    # M1 at B: no member of R divisible by a member of B
    m1_b = 0
    for x in par:
        for M in (6 * x - 1, 6 * x + 1):
            if M % mB[0] == 0 or M % mB[1] == 0:
                m1_b += 1
    # M1 below B: carrier x != c, |x| > c, d a member of c dividing a member of x
    m1_c = 0
    for c in range(1, B):
        p, d = par[c]
        if c == c0:
            continue
        ok = p is not None and p != c and abs(p) > c and d in (6 * c - 1, 6 * c + 1) and (
            (6 * p - 1) % d == 0 or (6 * p + 1) % d == 0)
        if not ok:
            m1_c += 1
    res["M1"] = m1_b + m1_c
    # M3: every proper factor of a member of B has its column in R
    m3 = 0
    for M in mB:
        for d in divisors(M):
            if d < M and colof(d) not in par:
                m3 += 1
    res["M3"] = m3
    # M4
    m4a = sum(1 for c, (p, d) in par.items() if p == c0 and v3(c) < k) if k >= 1 else 0
    m4b = 0
    if k >= 1:
        for c, (p, d) in par.items():
            if p is not None and v3(c) < k and (Lm % d == 0 or Lp % d == 0):
                m4b += 1
    res["M4"] = m4a + m4b
    # layers and run
    maxd = max(dist.values())
    layer = [0] * (maxd + 1)
    for c, t in dist.items():
        layer[t] += 1
    runs = []
    for t in range(maxd + 1):
        r = 0
        while (r + 1) in par and dist[r + 1] <= t:
            r += 1
        runs.append(r)
    res["open_layer"] = dist.get(1, None)
    # sides
    sm, cm = side_tree(Lm, bound)
    sp, cp = side_tree(Lp, bound)
    if sm is None or sp is None:
        la = "hypothesis fails (a leg member is prime)"
        Bm = bound_of(sm) if sm is not None else "-"
        Bp = bound_of(sp) if sp is not None else "-"
        miss_m = miss_p = []
    else:
        Bm, Bp = bound_of(sm), bound_of(sp)
        miss_m = [c for c in range(1, B) if c not in sm]
        miss_p = [c for c in range(1, B) if c not in sp]
        la = "holds" if not miss_m and not miss_p else "FALSE"
        if not (cm and cp):
            la += " (a side tree cut at the bound)"
    res.update(LA=la, Bm=Bm, Bp=Bp, miss_m=len(miss_m), miss_p=len(miss_p))
    if not detail:
        return res
    pr(f"### (n, k) = ({n}, {k})")
    pr(f"leg column m_{k} = {c0} (level {v3(c0)}); legs {Lm} = {fstr(Lm)}, {Lp} = {fstr(Lp)}")
    pr(f"tree complete: {complete}; classes: {len(par)}; time {el:.1f} s; layers 0..{maxd}")
    pr(f"B_{k}({n}) = {B}; miss kind at B: {kind}")
    for c in range(max(1, B - 2), B + 3):
        pr(f"  {'in R ' if c in par else 'MISSED'} {colstr(c)}")
    pr(f"M1 exceptions: {res['M1']} (members of R divisible by a member of B: {m1_b}; columns below B without a "
       f"carrier: {m1_c}); M3 exceptions: {m3}; M4 exceptions: {res['M4']}")
    pr("layer sizes: " + ", ".join(f"{t}: {layer[t]}" for t in range(maxd + 1)))
    pr("run after each layer: " + ", ".join(f"{t}: {runs[t]}" for t in range(maxd + 1)))
    if B > 1:
        t1 = dist[1]
        p, d = par[1]
        pr(f"run opened at layer {t1}: column 1 carried by {colstr(p)}, distance {dist[p]}, through its divisor "
           f"{d}")
        last = max(range(1, B), key=lambda c: (dist[c], c))
        p, d = par[last]
        pr(f"run completed at layer {dist[last]}: last column {last} (level {v3(last)}), carried by {colstr(p)}, "
           f"distance {dist[p]}, through its divisor {d}")
        # how the run columns are carried: by leg divisors, by partners
        byleg = sum(1 for c in range(1, B) if par[c][0] == c0)
        pr(f"columns below B carried directly by a leg member: {byleg} of {B - 1}")
    tw = sorted(c for c in range(1, B) if is_twin(c))
    deep = [c for c in tw if v3(c) >= k]
    pr(f"twin columns below B: {len(tw)}; of level >= {k}: {len(deep)}"
       + (f"; least {deep[0]}" if deep else ""))
    pr(f"LA: {la}; side bounds B^- = {Bm}, B^+ = {Bp}; columns below B missing from R^-: {len(miss_m)}"
       + (f" ({', '.join(map(str, miss_m))})" if miss_m else "")
       + f"; from R^+: {len(miss_p)}" + (f" ({', '.join(map(str, miss_p))})" if miss_p else ""))
    pr("")
    carr.append(f"## (n, k) = ({n}, {k}), B = {B}: c <- x [member of c | member of x]")
    line = []
    for c in range(1, B):
        p, d = par[c]
        a = "-" if d == 6 * c - 1 else "+"
        b = "-" if (6 * p - 1) % d == 0 else "+"
        line.append(f"{c}<-{p}[{a}|{b}]")
        if len(line) == 8:
            carr.append(" ".join(line))
            line = []
    if line:
        carr.append(" ".join(line))
    carr.append("")
    return res


def tk_table(pr):
    pr("## t_k: least twin column of level >= k")
    for k in range(1, 11):
        j = 1
        while not is_twin(3 ** k * j):
            j += 1
        y = 3 ** k * j
        pr(f"- t_{k} = {y} = 3^{k} * {j}, members ({6 * y - 1}, {6 * y + 1})")
    pr("")


def gate():
    out, carr = [], []

    def pr(s):
        out.append(s)
        open(DIR + "session145a_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

    pr("# Session 145, the covering bound (session145a.py gate)")
    pr("")
    pr("Classes = |x| classes (x != 0). Every factorization complete (sympy factorint, no cap). Bound per walk "
       f"{BOUND:.0f} s.")
    pr("")
    tk_table(pr)
    rows = []
    for k, ns in ((1, GATE1), (2, GATE2)):
        pr(f"## Level {k}")
        for n in ns:
            _fac.clear()
            _prime.clear()
            r = read(n, k, BOUND, pr, carr)
            rows.append(r)
            open(DIR + "session145a_carriers.txt", "w", encoding="utf-8").write("\n".join(carr) + "\n")
            print(f"({n},{k}) classes={r['classes']} B={r['B']} LA={r['LA']} t={r['time']:.0f}", file=sys.stderr,
                  flush=True)
    pr("## Summary")
    pr("| n | k | complete | classes | B | miss kind at B | M1 | M3 | M4 | run opens at layer | B^- | B^+ | LA |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pr(f"| {r['n']} | {r['k']} | {r['complete']} | {r['classes']} | {r['B']} | {r['kind']} | {r['M1']} | "
           f"{r['M3']} | {r['M4']} | {r['open_layer']} | {r['Bm']} | {r['Bp']} | {r['LA']} |")


def wide():
    out = []

    def pr(s):
        out.append(s)

    pr("# Session 145, wide check at level 1, bases 1..3000 (session145a.py wide)")
    pr("")
    pr("| n | complete | classes | B_1 | miss kind at B | M1 | M3 | M4 | run opens at layer | B^- | B^+ | LA |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|")
    tally = {}
    exc = [0, 0, 0]
    for n in range(1, 3001):
        if n % 200 == 0:
            _fac.clear()
            _prime.clear()
        r = read(n, 1, BOUND, pr, [], detail=False)
        pr(f"| {n} | {r['complete']} | {r['classes']} | {r['B']} | {r['kind']} | {r['M1']} | {r['M3']} | "
           f"{r['M4']} | {r['open_layer']} | {r['Bm']} | {r['Bp']} | {r['LA']} |")
        key = r["LA"].split(" (")[0]
        tally[key] = tally.get(key, 0) + 1
        exc[0] += r["M1"]
        exc[1] += r["M3"]
        exc[2] += r["M4"]
    pr("")
    pr(f"M1 exceptions {exc[0]}, M3 exceptions {exc[1]}, M4 exceptions {exc[2]}")
    pr("LA verdicts: " + ", ".join(f"{a}: {b}" for a, b in sorted(tally.items())))
    open(DIR + "session145a_wide.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    {"gate": gate, "wide": wide}[sys.argv[1]]()
