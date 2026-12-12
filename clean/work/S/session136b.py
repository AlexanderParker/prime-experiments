"""Session 136: floor walks from the leg column of level k.

Column x: members 1 - 6x, 1 + 6x. Prime step: to the column z of a prime factor p of a composite member, |1 - 6z| = p.
Above the floor of level k: |x| >= 3^k (members >= F_k = 6*3^k - 1). Floor walk: prime steps to columns above the
floor. A node with both members prime is a twin column; a node above the floor, not twin, with no prime step above the
floor is a floor stop.

Trees: n = 1..10 at k = 1, 2; n = 1, 2, 3 at k = 3. Factorizations through sympy.factorint with a cap of CAP seconds
per number; a capped number is reported as capped and its node is not classified.
"""
import multiprocessing as mp
import sys

from sympy import factorint, isprime

CAP = 120


def _fw(n, q):
    q.put(factorint(n))


_fcache = {}


def factor(n):
    n = abs(n)
    if n in _fcache:
        return _fcache[n]
    if n < 10 ** 18:
        f = factorint(n)
    else:
        q = mp.Queue()
        p = mp.Process(target=_fw, args=(n, q))
        p.start()
        p.join(CAP)
        if p.is_alive():
            p.terminate()
            f = None
        else:
            f = q.get()
    _fcache[n] = f
    return f


def col(p):
    return (1 - p) // 6 if p % 6 == 1 else (1 + p) // 6


def T(x):
    return x ** 3 - 3 * x


def fmt(f):
    if f is None:
        return "CAPPED"
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items())) or "1"


def omega_big(f):
    return sum(f.values())


def main():
    out = []
    pr = out.append
    summary = []
    total_stops = set()
    stop_rows_total = 0
    min_gears = None
    capped_total = 0
    law_class_bad = 0
    law_split_bad = 0
    law_split_checked = 0
    trees = [(1, n) for n in range(1, 11)] + [(2, n) for n in range(1, 11)] + [(3, n) for n in (1, 2, 3)]
    for (k, n) in trees:
        F = 6 * 3 ** k - 1
        N = F + 1
        floor = 3 ** k
        Y = 6 * n
        for _ in range(k):
            Y = T(Y)
        m = Y // 6
        pr(f"## k={k} n={n}  F_k={F}  N_k={N}")
        pr(f"Y = {Y}")
        fl = factor(Y - 1)
        fr = factor(Y + 1)
        pr(f"  Y - 1 = {fmt(fl)}")
        pr(f"  Y + 1 = {fmt(fr)}")
        # rows and their slots
        rows = []
        for leg, f in (("L", fl), ("R", fr)):
            if f is None:
                continue
            for p in sorted(f):
                rows.append((leg, p))
        pr("  rows (prime factors of the legs) and their mirror slots:")
        for leg, p in rows:
            rstar = p if p % 6 == 1 else -p
            s = 2 - rstar
            fs = factor(s) if abs(s) > 1 else {}
            cls = s % N
            if cls != 1:
                law_class_bad += 1
            tag = ""
            if fs is not None and len(fs) > 0 and not (len(fs) == 1 and list(fs.values())[0] == 1):
                if abs(s) < F * F:
                    law_split_checked += 1
                    if any(q % N in (1, N - 1) for q in fs):
                        law_split_bad += 1
            kind = "prime" if fs is not None and isprime(abs(s)) else ("CAPPED" if fs is None else "composite")
            if fs is not None and kind == "composite":
                if all(q < F for q in fs):
                    tag = "  [all prime factors below F_k]"
            deepf = [q for q in (fs or {}) if q % N in (1, N - 1)]
            if deepf:
                tag += f"  [prime factors +-1 mod N_k: {deepf}]"
            pr(f"    {leg}: r = {p}  r* = {rstar}  slot s = {s}  s mod N_k = {cls}  s = {fmt(fs) if abs(s) > 1 else s}"
               f"  ({kind}){tag}")
        # floor-walk tree
        nodes = {}
        order = []

        def expand(x):
            if x in nodes:
                return
            a, b = 1 - 6 * x, 1 + 6 * x
            pa, pb = isprime(abs(a)), isprime(abs(b))
            if pa and pb:
                nodes[x] = ("twin", [], [])
                order.append(x)
                return
            kids = []
            capped = False
            comps = []
            for mem, pm in ((a, pa), (b, pb)):
                if pm:
                    continue
                f = factor(mem)
                if f is None:
                    capped = True
                    continue
                comps.append(f)
                for p in f:
                    if p >= 5 and p != abs(mem):
                        z = col(p)
                        if abs(z) >= floor:
                            kids.append(z)
            kids = sorted(set(kids), key=lambda z: -abs(z))
            if kids:
                kind = "walk"
            elif capped:
                kind = "capped"
            else:
                kind = "stop"
            nodes[x] = (kind, kids, comps)
            order.append(x)
            for z in kids:
                expand(z)

        expand(m)
        pr("  floor-walk tree (prime steps above the floor; each node: column, members, kind):")
        seen = set()

        def show(x, ind):
            kind, kids, comps = nodes[x]
            mark = " (seen above)" if x in seen else ""
            label = {"twin": "TWIN COLUMN", "stop": "FLOOR STOP", "capped": "CAPPED", "walk": ""}[kind]
            tow = " [tower: 3^k | x]" if x % floor == 0 else ""
            pr(f"  {'  ' * ind}{x}  ({1 - 6 * x}, {1 + 6 * x})  {label}{tow}{mark}")
            if x in seen:
                return
            seen.add(x)
            for z in kids:
                show(z, ind + 1)

        sys.setrecursionlimit(10000)
        show(m, 1)
        twins = [x for x in nodes if nodes[x][0] == "twin"]
        stops = [x for x in nodes if nodes[x][0] == "stop"]
        caps = [x for x in nodes if nodes[x][0] == "capped"]
        capped_total += len(caps) + (1 if fl is None else 0) + (1 if fr is None else 0)
        for x in stops:
            total_stops.add((k, x))
            for f in nodes[x][2]:
                g = omega_big(f)
                if min_gears is None or g < min_gears:
                    min_gears = g
        row_cols = set()
        for leg, p in rows:
            if (leg == "L" and p == abs(Y - 1)) or (leg == "R" and p == abs(Y + 1)):
                continue
            row_cols.add(col(p))
        stop_rows = [z for z in row_cols if z in nodes and nodes[z][0] == "stop"]
        stop_rows_total += len(stop_rows)
        one_step = (nodes[m][0] == "twin") or any(nodes.get(z, ("",))[0] == "twin" for z in row_cols)
        fs_ok = len(twins) > 0
        big = max(twins, key=abs) if twins else None
        pr(f"  floorSink: {'yes' if fs_ok else 'no'};  twin column one step from the leg column: "
           f"{'yes' if one_step else 'no'};  largest twin column reached: "
           f"{(str(big) + ' (' + str(abs(1 - 6 * big)) + ', ' + str(abs(1 + 6 * big)) + ')') if big is not None else '-'}")
        pr(f"  twin columns reached: {sorted(twins, key=abs)}; in the tower (3^k | y): {[y for y in twins if y % floor == 0]}")
        pr(f"  nodes {len(nodes)}, twin columns {len(twins)}, floor stops {len(stops)}, capped {len(caps)}, "
           f"rows whose column is a floor stop {len(stop_rows)}")
        pr("")
        summary.append((k, n, fs_ok, one_step, big, len(nodes), len(twins), len(stops), len(stop_rows), len(caps)))
    print("# Session 136: floor walks from the leg columns")
    print()
    print("| k | n | floorSink | twin one step | largest twin column (members) | nodes | twin | floor stops | stop rows | capped |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (k, n, fs_ok, one, big, nn, nt, ns, nsr, nc) in summary:
        bt = f"{big} ({abs(1 - 6 * big)}, {abs(1 + 6 * big)})" if big is not None else "-"
        print(f"| {k} | {n} | {'yes' if fs_ok else 'no'} | {'yes' if one else 'no'} | {bt} | {nn} | {nt} | {ns} | {nsr} | {nc} |")
    print()
    s20 = [r for r in summary if r[0] <= 2]
    print("over the 20 trees (k = 1, 2): floorSink", sum(1 for r in s20 if r[2]), "of 20;",
          "rows whose column is a floor stop", sum(r[8] for r in s20), ";",
          "floor stops in all (distinct per tree)", sum(r[7] for r in s20))
    print("level 3: floorSink", [r[2] for r in summary if r[0] == 3], "; twin one step", [r[3] for r in summary if r[0] == 3])
    print("least number of gears (with multiplicity) in a composite member of a floor stop:", min_gears)
    print("law: row slots not 1 mod N_k:", law_class_bad)
    print("law: composite row slots below F_k^2 checked", law_split_checked, "; with a prime factor +-1 mod N_k:", law_split_bad)
    print("capped numbers or nodes:", capped_total, "(cap", CAP, "s per number above 10^18)")
    print()
    print("\n".join(out))


if __name__ == "__main__":
    main()
