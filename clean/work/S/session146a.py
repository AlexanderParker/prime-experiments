"""Session 146, the detour: deep stops and the return step.

N_k = 2 * 3^(k+1). Class of a (coprime to 6): cl(a) = log_5(a mod N_k) mod 3^k, in G_k = (Z/N_k)^* / {+-1}.
R_k(n): breadth-first walk on |x| classes from the leg column m_k = T^k(6n)/6; from a class c every proper divisor
d > 1 of 6c - 1 and of 6c + 1 gives the class of d; twin columns are not expanded. D_k(n): the same walk keeping only
divisors d with cl(d) = 0 (columns of level >= k). Every factorization complete (sympy factorint, no cap).

Checks: ST (stops: each member's class sequence minimal zero-sum, at most 3^k factors, no class-0 factor in a
composite member, the k = 1 list), RZ (every column of level < k of R_k(n) with a member of >= 3^k prime factors has
a step into level >= k), RT (on every shortest walk to a nearest twin column of level >= k, the final run of level
>= k is the twin column alone).

Usage: session146a.py gate -> session146a_out.txt ; session146a.py wide -> session146a_wide.txt
"""
import sys
from collections import deque

from sympy import factorint, isprime

DIR = "C:/dev/clean/work/S/"
GATE = [(34, 1), (2, 2), (7, 2), (8, 2), (9, 2), (11, 2)]
WALK_CAP = 400

_fac = {}
_prime = {}
_log = {}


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
    return [d for d in ds if 1 < d < m]


def omega(m):
    return sum(e for _, e in fac(m))


def logtab(k):
    if k not in _log:
        N = 2 * 3 ** (k + 1)
        t = {}
        a = 1
        for e in range(2 * 3 ** k):
            t[a] = e % 3 ** k
            a = a * 5 % N
        assert len(t) == 2 * 3 ** k
        _log[k] = t
    return _log[k]


def cl(a, k):
    return logtab(k)[abs(a) % (2 * 3 ** (k + 1))]


def fstr(m, k=None):
    m = abs(m)
    if m == 1:
        return "1"
    parts = []
    for p, e in fac(m):
        s = f"{p}^{e}" if e > 1 else f"{p}"
        if k is not None:
            s += f"[{cl(p, k)}]"
        parts.append(s)
    return " * ".join(parts)


def seq(m, k):
    return sorted(cl(p, k) for p, e in fac(m) for _ in range(e))


def leg_column(n, k):
    Y = 6 * n
    for _ in range(k):
        Y = tc(Y)
    return Y // 6


def edges(c, k, deep_only):
    out = []
    for M in (6 * c - 1, 6 * c + 1):
        for d in divisors(M):
            if deep_only and cl(d, k) != 0:
                continue
            c2 = colof(d)
            if c2 != c:
                out.append((c2, M, d))
    return out


def bfs(c0, k, deep_only):
    dist = {c0: 0}
    preds = {c0: []}
    dq = deque([c0])
    while dq:
        c = dq.popleft()
        if c != c0 and is_twin(c):
            continue
        for c2, M, d in edges(c, k, deep_only):
            if c2 not in dist:
                dist[c2] = dist[c] + 1
                preds[c2] = [(c, M, d)]
                dq.append(c2)
            elif dist[c2] == dist[c] + 1:
                preds[c2].append((c, M, d))
    return dist, preds


def count_paths(preds, c, memo):
    if c in memo:
        return memo[c]
    r = 1 if not preds[c] else sum(count_paths(preds, p, memo) for p, _, _ in preds[c])
    memo[c] = r
    return r


def walks_to(preds, c, cap):
    """All walks (lists of (column, M, d) with M, d the step INTO the column) ending at c, up to cap."""
    res = []

    def rec(x, tail):
        if len(res) >= cap:
            return
        if not preds[x]:
            res.append([(x, None, None)] + tail)
            return
        for p, M, d in preds[x]:
            rec(p, [(x, M, d)] + tail)

    rec(c, [])
    return res


def colstr(c, k):
    return (f"column {c} (level {v3(c)}): {6 * c - 1} = {fstr(6 * c - 1, k)}, "
            f"{6 * c + 1} = {fstr(6 * c + 1, k)}")


def st3_ok(s):
    return s in ([0], [1, 2], [1, 1, 1], [2, 2, 2])


def read(n, k, pr, detail):
    c0 = leg_column(n, k)
    distR, predR = bfs(c0, k, False)
    distD, _ = bfs(c0, k, True)
    deepR = [c for c in distR if c != c0 and is_twin(c) and v3(c) >= k]
    deepD = [c for c in distD if c != c0 and is_twin(c) and v3(c) >= k]
    res = dict(n=n, k=k, R=len(distR), D=len(distD), deepR=len(deepR), deepD=len(deepD))
    # stops
    stops = [c for c in distD if not is_twin(c) and not edges(c, k, True)]
    st_exc = 0
    st_lines = []
    for c in sorted(stops, key=lambda c: distD[c]):
        for M in (6 * c - 1, 6 * c + 1):
            s = seq(M, k)
            om = len(s)
            minimal = (sum(s) % 3 ** k == 0) and not any(cl(d, k) == 0 for d in divisors(M))
            st2 = prime(M) or all(x != 0 for x in s)
            st3 = (k != 1) or st3_ok(s)
            if not (minimal and om <= 3 ** k and st2 and st3):
                st_exc += 1
        # reach of the stop
        dS, _ = bfs(c, k, False)
        hit = any(x != c and is_twin(x) and v3(x) >= k for x in dS)
        st_lines.append(f"- stop {colstr(c, k)}; class sequences {seq(6 * c - 1, k)}, {seq(6 * c + 1, k)}; "
                        f"distance in D {distD[c]}; reach {len(dS)} classes, twin column of level >= {k} in it: "
                        f"{'yes' if hit else 'no'}")
    res["stops"] = len(stops)
    res["ST"] = st_exc
    # RZ2
    rz_exc = 0
    rz_forced = 0
    for c in distR:
        if v3(c) >= k:
            continue
        for M in (6 * c - 1, 6 * c + 1):
            if omega(M) >= 3 ** k:
                rz_forced += 1
                if not any(cl(d, k) == 0 for d in divisors(M)):
                    rz_exc += 1
    res["RZ"] = rz_exc
    res["RZforced"] = rz_forced
    # shortest walks to the nearest deep twin columns
    rt = "-"
    walk_lines = []
    if deepR and not deepD:
        dmin = min(distR[c] for c in deepR)
        targets = sorted(c for c in deepR if distR[c] == dmin)
        memo = {}
        total = sum(count_paths(predR, t, memo) for t in targets)
        ws = []
        for t in targets:
            ws += walks_to(predR, t, WALK_CAP - len(ws))
        res.update(dmin=dmin, targets=targets, nwalks=total)
        fails = 0
        kinds = set()
        for w in ws:
            levels = [v3(x) for x, _, _ in w]
            first_low = next(i for i, L in enumerate(levels) if L < k)
            j = len(w)
            while j > 0 and levels[j - 1] >= k:
                j -= 1
            run = len(w) - j
            ry, _, _ = w[j - 1]
            _, rM, rd = w[j]
            kind = "prime" if prime(rd) else "composite"
            kinds.add(kind)
            ok = run == 1
            if not ok:
                fails += 1
            dx, _, _ = w[first_low - 1]
            _, dM, dd = w[first_low]
            walk_lines.append(f"- walk {' -> '.join(str(x) for x, _, _ in w)}; levels {', '.join(map(str, levels))}; "
                              f"final run {run}; RT {'holds' if ok else 'FALSE'}")
            walk_lines.append(f"    departure: column {dx} (level {v3(dx)}), member {dM} = {fstr(dM, k)} "
                              f"(class {cl(dM, k)}), divisor {dd} = {fstr(dd, k)} (class {cl(dd, k)}) -> column "
                              f"{w[first_low][0]} (level {levels[first_low]})")
            walk_lines.append(f"    return: column {ry} (level {v3(ry)}), member {rM} = {fstr(rM, k)} (class "
                              f"{cl(rM, k)}, {omega(rM)} prime factors), divisor {rd} = {fstr(rd, k)} (class "
                              f"{cl(rd, k)}), kind {kind} -> {colstr(w[j][0], k)}")
            for x, M, d in w[1:]:
                pass
        rt = "holds" if fails == 0 else f"FALSE ({fails} of {len(ws)} walks read)"
        res.update(rt=rt, kinds="/".join(sorted(kinds)), read=len(ws))
    res["rt"] = rt
    if detail:
        pr(f"### (n, k) = ({n}, {k})")
        pr(f"leg {colstr(c0, k)}")
        pr(f"R_{k}({n}): {len(distR)} classes, twin columns of level >= {k}: {len(deepR)}; D_{k}({n}): {len(distD)} "
           f"classes ({', '.join(map(str, sorted(distD)))}), twin columns of level >= {k}: {len(deepD)}")
        pr(f"deep stops: {len(stops)}; ST exceptions {st_exc}")
        for line in st_lines:
            pr(line)
        pr(f"RZ: columns of level < {k} with a member of >= 3^{k} prime factors: {rz_forced} members; exceptions "
           f"{rz_exc}")
        if deepR and not deepD:
            pr(f"nearest twin columns of level >= {k}: {res['targets']} at distance {res['dmin']}; shortest walks: "
               f"{res['nwalks']} (read: {res['read']}); RT: {rt}")
            for line in walk_lines:
                pr(line)
        pr("")
    return res


def gate():
    out = []

    def pr(s):
        out.append(s)
        open(DIR + "session146a_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

    pr("# Session 146, the detour (session146a.py gate)")
    pr("")
    pr("Classes in G_k = (Z/N_k)^*/{+-1} = Z/3^k, log base 5; a prime factor is printed p[class]. Every factorization "
       "complete (sympy factorint, no cap). Walks are lists of |x| classes from the leg column.")
    pr("")
    rows = []
    for n, k in GATE:
        _fac.clear()
        _prime.clear()
        rows.append(read(n, k, pr, True))
    pr("## Summary")
    pr("| n | k | R classes | D classes | deep twins in R | in D | stops | ST exc | RZ forced members | RZ exc | "
       "distance | shortest walks | RT | return kinds |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pr(f"| {r['n']} | {r['k']} | {r['R']} | {r['D']} | {r['deepR']} | {r['deepD']} | {r['stops']} | {r['ST']} | "
           f"{r['RZforced']} | {r['RZ']} | {r.get('dmin', '-')} | {r.get('nwalks', '-')} | {r['rt']} | "
           f"{r.get('kinds', '-')} |")


def wide():
    out = []
    rows = []

    def pr(s):
        out.append(s)

    tally = dict(bases=0, ST=0, RZ=0, RZforced=0, stops=0, rt_hold=0, rt_false=0, walks=0)
    for n in range(1, 3001):
        if n % 300 == 0:
            _fac.clear()
            _prime.clear()
        r = read(n, 1, pr, False)
        tally["ST"] += r["ST"]
        tally["RZ"] += r["RZ"]
        tally["RZforced"] += r["RZforced"]
        if r["deepR"] and not r["deepD"]:
            tally["bases"] += 1
            tally["stops"] += r["stops"]
            tally["walks"] += r["nwalks"]
            if r["rt"] == "holds":
                tally["rt_hold"] += 1
            else:
                tally["rt_false"] += 1
            rows.append(r)
    lines = ["# Session 146, wide check at level 1, bases 1..3000 (session146a.py wide)", "",
             "Wide set: the bases with a twin column of level >= 1 in R_1(n) and none in D_1(n). ST and RZ are "
             "checked at every base 1..3000.", "",
             f"ST exceptions (all 3,000 bases): {tally['ST']}; RZ forced members (all bases): {tally['RZforced']}, "
             f"exceptions {tally['RZ']}",
             f"wide set: {tally['bases']} bases; stops in them {tally['stops']}; shortest walks {tally['walks']}; "
             f"RT holds at {tally['rt_hold']} bases, FALSE at {tally['rt_false']}", "",
             "| n | R classes | D classes | stops | nearest deep twins | distance | shortest walks | RT | return kinds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['n']} | {r['R']} | {r['D']} | {r['stops']} | {', '.join(map(str, r['targets']))} | "
                     f"{r['dmin']} | {r['nwalks']} | {r['rt']} | {r['kinds']} |")
    # full readings of the bases where RT fails
    fails = [r['n'] for r in rows if r['rt'] != 'holds']
    lines.append("")
    lines.append(f"## Bases where RT fails: {len(fails)}; the first {min(12, len(fails))} read in full "
                 f"(every base's row is in the table above)")
    lines.append("")
    open(DIR + "session146a_wide.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    detail = []
    for n in fails[:12]:
        read(n, 1, detail.append, True)
    open(DIR + "session146a_wide.txt", "a", encoding="utf-8").write("\n".join(detail) + "\n")


if __name__ == "__main__":
    {"gate": gate, "wide": wide}[sys.argv[1]]()
