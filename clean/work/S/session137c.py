"""Session 137: the three trees of the record (n = 34, 2600 at level 1; n = 11 at level 2) in full, the walk LW on
the 23 trees of session 136 and the three, and the floor-stop rows against the closed cells of their bases.

Tree: floor walks by prime steps (session 136): nodes are columns x with |x| >= 3^k; a prime step goes to the column
of a prime factor p >= 5 of a composite member. LW: from the largest prime of the two legs, step each time to the
column of the largest prime factor of the composite member; stop at a twin column or when that factor is below F_k.
Floor-stop rows: rows (prime factors of the legs) whose column is a floor stop. For each, the gears of its slot and
whether the class (leg, side, r mod 8) of the row is allowed for the gear by the leg law and the slot law.
All factorizations complete (sympy); a number above 10^18 is given CAP seconds and reported if capped.
"""
import multiprocessing as mp

from sympy import factorint, isprime

CAP = 300
_cache = {}


def _fw(n, q):
    q.put(factorint(n))


def factor(n):
    n = abs(n)
    if n in _cache:
        return _cache[n]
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
    _cache[n] = f
    return f


def col(p):
    return (1 - p) // 6 if p % 6 == 1 else (1 + p) // 6


def T(x):
    return x ** 3 - 3 * x


def fmt(f):
    if f is None:
        return "CAPPED"
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))


def leg_sym(a, r):
    a %= r
    if a == 0:
        return 0
    return 1 if pow(a, (r - 1) // 2, r) == 1 else -1


def chi4(m):
    return 1 if m % 4 == 1 else -1


def two_char(c):
    return 1 if c % 8 in (1, 7) else -1


def sqfree(m):
    return {p for p, e in factorint(abs(m)).items() if e % 2 == 1}


def allowed_class(n, g, leg, e, c):
    X = 6 * n
    A, B = sqfree(X + 2), sqfree(X - 2)
    m1, t2 = chi4(c), two_char(c)
    p3 = e * m1
    gr = two_char(g) * ((e * m1) if g % 4 == 3 else 1)
    needA = 1 if leg == 1 else p3
    needB = e if leg == 1 else m1
    for D, need in ((A, needA), (B, needB)):
        odd = [p for p in D if p != 2]
        val = t2 if 2 in D else 1
        if odd == [g]:
            val *= gr
        elif odd != []:
            continue
        if val != need:
            return False
    return True


def tree(k, n, pr):
    F = 6 * 3 ** k - 1
    floor = 3 ** k
    Y = 6 * n
    for _ in range(k):
        Y = T(Y)
    m = Y // 6
    fl, fr = factor(Y - 1), factor(Y + 1)
    pr(f"## k={k} n={n}  F_k={F}")
    pr(f"Y = {Y};  Y - 1 = {fmt(fl)};  Y + 1 = {fmt(fr)}")
    nodes = {}

    def expand(x):
        if x in nodes:
            return
        a, b = 1 - 6 * x, 1 + 6 * x
        pa, pb = isprime(abs(a)), isprime(abs(b))
        if pa and pb:
            nodes[x] = ("twin", [])
            return
        kids = []
        for mem, pm in ((a, pa), (b, pb)):
            if pm:
                continue
            f = factor(mem)
            for p in f:
                if p >= 5 and p != abs(mem) and abs(col(p)) >= floor:
                    kids.append(col(p))
        kids = sorted(set(kids), key=lambda z: -abs(z))
        nodes[x] = ("walk" if kids else "stop", kids)
        for z in kids:
            expand(z)

    expand(m)
    seen = set()

    def show(x, ind):
        kind, kids = nodes[x]
        lab = {"twin": "TWIN COLUMN", "stop": "FLOOR STOP", "walk": ""}[kind]
        a, b = 1 - 6 * x, 1 + 6 * x
        fa = "prime" if isprime(abs(a)) else fmt(factor(a))
        fb = "prime" if isprime(abs(b)) else fmt(factor(b))
        pr(f"  {'  ' * ind}{x}  ({a} = {fa}; {b} = {fb})  {lab}{' (seen above)' if x in seen else ''}")
        if x in seen:
            return
        seen.add(x)
        for z in kids:
            show(z, ind + 1)

    show(m, 0)
    twins = [x for x in nodes if nodes[x][0] == "twin"]
    pr(f"  floorSink: {'yes' if twins else 'no'}; twin columns: {sorted(twins, key=abs)}; floor stops: "
       f"{sorted([x for x in nodes if nodes[x][0] == 'stop'], key=abs)}")
    # LW
    rows = sorted(set(fl or {}) | set(fr or {}))
    big = max(rows)
    x = col(big)
    path = [x]
    while True:
        a, b = 1 - 6 * x, 1 + 6 * x
        if isprime(abs(a)) and isprime(abs(b)):
            end = "twin column"
            break
        comp = [mm for mm in (a, b) if not isprime(abs(mm))]
        P = max(max(factor(mm)) for mm in comp)
        if P < F:
            end = "floor stop"
            break
        x = col(P)
        path.append(x)
    pr(f"  LW from the largest row {big}: {' -> '.join(str(z) for z in path)}; ends at a {end}")
    # floor-stop rows against the cells
    res = []
    for leg, f in ((-1, fl), (1, fr)):
        for r in sorted(f or {}):
            z = col(r)
            if r < 5 or z not in nodes or nodes[z][0] != "stop":
                continue
            e = 1 if r % 6 == 1 else -1
            s = 2 - e * r
            fs = factor(s)
            bad = [g for g in fs if g >= 5 and not allowed_class(n, g, leg, e, r % 8)]
            res.append((r, leg, e, s, fmt(fs), bad))
            pr(f"  floor-stop row {r} (leg {'+' if leg == 1 else '-'}, side {'+' if e == 1 else '-'}, r mod 8 = "
               f"{r % 8}): slot {s} = {fmt(fs)}; gears of the slot in a closed class: {bad if bad else 'none'}")
    pr("")
    return (k, n, bool(twins), end, res)


def main():
    out = []
    pr = out.append
    trees = [(1, n) for n in range(1, 11)] + [(2, n) for n in range(1, 11)] + [(3, n) for n in (1, 2, 3)] + \
            [(1, 34), (1, 2600), (2, 11)]
    results = [tree(k, n, pr) for (k, n) in trees]
    print("# Session 137: the three trees, LW, and the floor-stop rows against the closed cells")
    print()
    print("| k | n | floorSink | LW ends at | floor-stop rows | with a closed-class gear |")
    print("|---|---|---|---|---|---|")
    lw_stop = []
    total_rows = total_bad = 0
    for (k, n, fs, end, res) in results:
        nb = sum(1 for r in res if r[5])
        total_rows += len(res)
        total_bad += nb
        if end == "floor stop":
            lw_stop.append((k, n))
        print(f"| {k} | {n} | {'yes' if fs else 'no'} | {end} | {len(res)} | {nb} |")
    print()
    print("LW ends at a floor stop at:", lw_stop, f"({len(lw_stop)} of {len(results)})")
    print("floor-stop rows:", total_rows, "; with a gear of the slot in a closed class:", total_bad)
    print()
    print("\n".join(out))


if __name__ == "__main__":
    main()
