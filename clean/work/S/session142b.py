"""Session 142: the mechanism of the keep tree.

Level 1, bases n = 1..3000, and the 26 trees of session 141 (n = 1..12 at k = 1, 2; (34, 1); (2600, 1)).
Rows: every prime >= 5 dividing a leg T^k(6n) -+ 1 (a prime leg is its own row).
Kept step: p (depth >= k) -> prime gear g of slot(p) = 2 - p* with depth(g) >= k. A walk ends at a prime with a prime
slot (its column is a twin column, of level depth(p)). The walk is not continued from an end.
D, E: the deep part (prime powers of the slot with depth >= k) and the shallow part (the rest, signed).
Every factorization is complete (sympy factorint, no cap).
Outputs: session142b_out.txt (summary, KW1, KW3, KW4, mirror, kept-step counts),
         session142c_out.txt (KW2: the 230 cases in full).
"""
from functools import lru_cache

from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session142b_out.txt"
OUT2 = "C:/dev/clean/work/S/session142c_out.txt"
NMAX = 3000


def Fk(k):
    return 6 * 3 ** k - 1


def depth(a):
    # depth of a number other than +-1 (for +-1, a * a - 1 = 0 and the depth is unbounded)
    assert abs(a) != 1
    m = a * a - 1
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


def col(r):
    return (1 - rstar(r)) // 6


def tc(x):
    return x * x * x - 3 * x


@lru_cache(maxsize=None)
def fac(n):
    return tuple(sorted(factorint(abs(n)).items()))


@lru_cache(maxsize=None)
def twin(p):
    return isprime(abs(slot(p)))


def fstr(n):
    f = fac(n)
    sg = "-" if n < 0 else ""
    return sg + " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in f) if f else str(n)


def DE(p, k):
    s = slot(p)
    D = 1
    for q, e in fac(s):
        if depth(q) >= k:
            D *= q ** e
    return D, s // D


def legs(n, k):
    Y = 6 * n
    for _ in range(k):
        Y = tc(Y)
    return Y - 1, Y + 1


def rows_of(n, k):
    """rows with their leg sign: list of (r, sign) where sign '-' for Y - 1, '+' for Y + 1."""
    Lm, Lp = legs(n, k)
    out = []
    for L, sg in ((Lm, "-"), (Lp, "+")):
        for q, _ in fac(L):
            if q >= 5:
                out.append((q, sg))
    return out


def kept_gears(p, k):
    return [q for q, _ in fac(slot(p)) if q >= 5 and depth(q) >= k]


def walks_from(p, k, path=None):
    """All kept walks from p, as lists of primes, ending at a prime with a prime slot."""
    path = (path or []) + [p]
    if twin(p):
        return [path]
    out = []
    for g in kept_gears(p, k):
        out += walks_from(g, k, path)
    return out


def tree(n, k):
    """(rows, keep-tree primes, set of kept edges)."""
    rows = rows_of(n, k)
    seen = set()
    edges = set()
    stack = [r for r, _ in rows]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if twin(p):
            continue
        for g in kept_gears(p, k):
            edges.add((p, g))
            stack.append(g)
    return rows, seen, edges


def classify(n, k):
    Lm, Lp = legs(n, k)
    legtwin = isprime(Lm) and isprime(Lp)
    rows, K, edges = tree(n, k)
    rt = legtwin or any(twin(r) for r, _ in rows)
    ks = legtwin or any(twin(p) for p in K)
    return legtwin, rt, ks, rows, K, edges


def main():
    out = []
    pr = out.append
    out2 = []
    pr2 = out2.append
    pr("# Session 142: the mechanism of the keep tree (session142b.py)")
    pr("")
    # ---------------- gate and classification at level 1 ----------------
    cls = {}
    for n in range(1, NMAX + 1):
        cls[n] = classify(n, 1)
    A = [n for n in cls if cls[n][1]]
    B = [n for n in cls if not cls[n][1] and cls[n][2]]
    C = [n for n in cls if not cls[n][1] and not cls[n][2]]
    pr("## Gate: level 1, n = 1..3000")
    pr(f"rowTwin (twin at the leg or a row with a prime slot): {len(A)}; keepSink without rowTwin: {len(B)}; "
       f"neither: {len(C)}")
    first = []
    for n in B[:15]:
        _, _, _, rows, K, _ = cls[n]
        ends = sorted({abs(p) for p in K if twin(p)})
        first.append(f"({n}, {' and '.join(str(e) for e in ends)})")
    pr("first fifteen of the keep-only bases, (n, twin members reached): " + ", ".join(first))
    pr("")
    # ---------------- KW2: the cases ----------------
    pr2("# Session 142, KW2: the keep-only bases at level 1, n = 1..3000, every kept walk that ends (session142b.py)")
    pr2("")
    pr2("Per base: the legs with their complete factorizations; per walk: the row (its leg), the slot of each prime")
    pr2("with its complete factorization, D and E, the depth of each kept gear, the twin column reached (z, members,")
    pr2("level) and the walk length (number of kept steps).")
    pr2("")
    shortest = {}
    meet = []
    lens_all = {}
    for n in B:
        _, _, _, rows, K, _ = cls[n]
        Lm, Lp = legs(n, 1)
        pr2(f"## n = {n}: legs {Lm} = {fstr(Lm)}, {Lp} = {fstr(Lp)}")
        wl = []
        side_cols = {"-": set(), "+": set()}
        for r, sg in rows:
            for w in walks_from(r, 1):
                if len(w) == 1:
                    continue
                wl.append((len(w) - 1, r, sg, w))
                e = w[-1]
                z = col(e)
                side_cols[sg].add(abs(z))
        wl.sort()
        for L, r, sg, w in wl:
            e = w[-1]
            z = col(e)
            zz = abs(z)
            lvl = depth(e)
            parts = []
            for p in w[:-1]:
                D, E = DE(p, 1)
                parts.append(f"{p}(d{depth(p)}) slot {slot(p)} = {fstr(slot(p))}, D = {D}, E = {E}")
            pr2(f"- length {L}: row {r} on leg {sg}; " + "; -> ".join(parts)
                + f"; -> end {e}(d{depth(e)}), twin column z = {zz} ({6 * zz - 1}, {6 * zz + 1}), level {lvl}")
            lens_all[L] = lens_all.get(L, 0) + 1
        shortest[n] = wl[0][0]
        both = side_cols["-"] & side_cols["+"]
        if both:
            meet.append((n, sorted(both)))
        pr2(f"  shortest walk {shortest[n]}; twin columns reached from leg -: {sorted(side_cols['-'])}, "
            f"from leg +: {sorted(side_cols['+'])}")
        pr2("")
    pr("## KW2: shortest kept walk per keep-only base (230 bases, every walk in session142c_out.txt)")
    dist = {}
    for n in B:
        dist[shortest[n]] = dist.get(shortest[n], 0) + 1
    pr("| shortest walk length | bases |")
    pr("|---|---|")
    for L in sorted(dist):
        pr(f"| {L} | {dist[L]} |")
    pr("bases whose shortest walk has length >= 2: " + (", ".join(str(n) for n in B if shortest[n] >= 2) or "none"))
    pr("| walk length (all walks) | walks |")
    pr("|---|---|")
    for L in sorted(lens_all):
        pr(f"| {L} | {lens_all[L]} |")
    pr("")
    # ---------------- KW1 checks ----------------
    pr("## KW1: the shallow part E of every slot of a keep-tree prime (level 1, n <= 3000, and the 26 trees)")
    trees26 = [(n, k) for k in (1, 2) for n in range(1, 13)] + [(34, 1), (2600, 1)]
    slots_checked = set()
    exa = exb = exc = 0
    single = []
    nD1 = 0
    allk = [(n, 1) for n in range(1, NMAX + 1)] + [t for t in trees26 if t[1] == 2]
    for (n, k) in allk:
        K = cls[n][4] if k == 1 else tree(n, k)[1]
        for p in K:
            if (p, k) in slots_checked:
                continue
            slots_checked.add((p, k))
            D, E = DE(p, k)
            if D == 1:
                nD1 += 1
            if abs(E) != 1 and depth(E) < k:
                exa += 1
            if abs(E) != 1:
                fe = fac(E)
                ds = []
                for q, e in fe:
                    ds += [depth(q)] * e
                m = min(ds)
                if ds.count(m) < 2:
                    exb += 1
                if len(fe) == 1:
                    q, e = fe[0]
                    single.append((p, k, q, e))
                    if e % 3 != 0:
                        exc += 1
    pr(f"slots read (distinct (prime, level)): {len(slots_checked)}; with D = 1: {nD1}")
    pr(f"E at depth k: exceptions {exa}")
    pr(f"E != +-1 with its least depth at least twice (with multiplicity): exceptions {exb}")
    pr(f"E a single prime power q^e: {len(single)} cases " + (", ".join(
        f"(p {p}, k {k}, E = {q}^{e})" for p, k, q, e in single) or "") + f"; with 3 not dividing e: {exc}")
    pr("")
    # ---------------- KW3 ----------------
    pr("## KW3: the reach of the twin columns z = 3 (17, 19) and z = 12 (71, 73) from the level-1 rows, n <= 3000")
    s3a = 0
    reach = {17: set(), 19: set(), 71: set(), 73: set()}
    for n in range(1, NMAX + 1):
        for r, sg in cls[n][3]:
            x = col(r)
            s = slot(r)
            for z in (3, 12):
                qm, qp = 6 * z - 1, 6 * z + 1
                lhs = (s % qm == 0) or (s % qp == 0)
                rhs = ((x + z) % qm == 0) or ((x - z) % qp == 0)
                if lhs != rhs:
                    s3a += 1
                if s % qm == 0 and r != qm:
                    reach[qm].add(n)
                if s % qp == 0 and r != qp:
                    reach[qp].add(n)
    pr(f"S3a: rows checked against the teeth x = -z mod q-, x = z mod q+: exceptions {s3a}")
    for q in (17, 19, 71, 73):
        pr(f"### q = {q}: bases reaching q from a row: {len(reach[q])} of {NMAX}")
        pr("| n mod q | bases | reaching | leg - mod q | leg + mod q |")
        pr("|---|---|---|---|---|")
        uniform = []
        for c in range(q):
            ns = [n for n in range(1, NMAX + 1) if n % q == c]
            rc = sum(1 for n in ns if n in reach[q])
            Lm, Lp = legs(c if c else q, 1)
            pr(f"| {c} | {len(ns)} | {rc} | {Lm % q} | {Lp % q} |")
            if rc == 0 or rc == len(ns):
                uniform.append(c)
        pr(f"classes with one outcome only: {uniform if uniform else 'none'}")
        pr("")
    # ---------------- mirror ----------------
    pr("## Mirror: keep-only bases whose kept walks from leg - and leg + reach a common twin column")
    pr(f"{len(meet)} of {len(B)}: " + (", ".join(f"{n} {z}" for n, z in meet) or "none"))
    pr("")
    # ---------------- KW4: level-2 trees ----------------
    pr("## KW4: the twelve level-2 trees (n = 1..12, k = 2), every keep-tree prime with D and E")
    for n in range(1, 13):
        legtwin, rt, ks, rows, K, edges = classify(n, 2)
        Lm, Lp = legs(n, 2)
        pr(f"### n = {n}: legs {Lm} = {fstr(Lm)}, {Lp} = {fstr(Lp)}")
        pr(f"rowTwin {rt}, keepSink {ks}, kept edges {sorted(edges)}")
        for p in sorted(K):
            D, E = DE(p, 2)
            tag = "twin end" if twin(p) else ("no kept step (D = 1)" if D == 1 else "kept step(s)")
            ed = ", ".join(f"{q}(d{depth(q)})" for q, _ in fac(slot(p)))
            pr(f"- {p}(d{depth(p)}): slot {slot(p)} = {fstr(slot(p))}; gear depths {ed}; D = {D}, E = {E}; {tag}")
        ends = sorted({p for p in K if twin(p)})
        pr("twin columns reached: " + (", ".join(
            f"z = {abs(col(p))} ({6 * abs(col(p)) - 1}, {6 * abs(col(p)) + 1}) level {depth(p)}" for p in ends) or "none"))
        pr("")
    # ---------------- kept step counts on the 26 trees ----------------
    pr("## Kept steps on the 26 trees, by definition")
    cA = cB = cC = cD = 0
    for (n, k) in trees26:
        rows, K, edges = tree(n, k)
        cA += len(edges)
        cB += sum(1 for p, g in edges if abs(slot(p)) != g)
        # all kept steps from every keep-tree prime, also from the ends
        for p in K:
            for g in kept_gears(p, k):
                cC += 1
                if abs(slot(p)) != g:
                    cD += 1
    pr(f"(i) kept edges from primes without a prime slot, per tree, summed: {cA}")
    pr(f"(ii) the same with cofactor != +-1: {cB}")
    pr(f"(iii) kept steps from every keep-tree prime, the ends included, per tree, summed: {cC}")
    pr(f"(iv) the same with cofactor != +-1: {cD}")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    open(OUT2, "w", encoding="utf-8").write("\n".join(out2) + "\n")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
