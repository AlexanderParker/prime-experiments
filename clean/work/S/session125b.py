"""Session 125, parts 2 and 3: the window of the regime as fields, and the scale step.

Scale j: N = 6 * 3^j, F = N - 1, window W_j = {1, ..., F - 2}, gears 5 <= p < F.
The members of column w are N w - 1 (left, L; = |1 - 6y|) and N w + 1 (right, R; = 1 + 6y), y = 3^j w.
Gear p strikes L at w = N^(-1) mod p and R at w = -N^(-1) mod p.
Field: one row per gear, one character per column (. no strike, L, R). Per column: the first (least) gear that
strikes, the member, the tooth residue r (w = r + m p with r in (-p/2, p/2)) and m. Open columns: no gear.
Checks: window bound; open iff both members prime (B1); tooth pair return order ord+-(3 mod p).
Scale step j -> j + 1 (j = 1..4): the open columns of j + 1 against the rule (old gears on 3w at scale j, joining gears
F_j <= p < F_(j+1) on w at scale j + 1); carried and new open columns; the columns the old gears leave open, their
member factorizations (prime or two primes >= F_j), and the joining gears that close them.
"""
import sys

from sympy import factorint, isprime, primerange

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def ordpm(a, p):
    y, s = a % p, 1
    while y not in (1, p - 1):
        y = y * a % p
        s += 1
    return s, (1 if y == 1 else -1)


def ordp(a, p):
    y, s = a % p, 1
    while y != 1:
        y = y * a % p
        s += 1
    return s


def sres(x, p):
    r = x % p
    return r - p if r > p // 2 else r


def scale(j):
    N = 6 * 3 ** j
    F = N - 1
    W = list(range(1, F - 1))
    gears = list(primerange(5, F))
    return N, F, W, gears


def strikes(N, p, w):
    if (N * w - 1) % p == 0:
        return "L"
    if (N * w + 1) % p == 0:
        return "R"
    return None


bad = {"window": 0, "B1": 0, "return": 0}
OPEN = {}
for j in range(1, 6):
    N, F, W, gears = scale(j)
    wmax = max(w for w in range(1, F * F) if N * w + 1 < F * F)
    if wmax != F - 2:
        bad["window"] += 1
    pr(f"## scale j = {j}: N = {N}, F = {F}, window w = 1..{F - 2} ({len(W)} columns), gears 5..{gears[-1]} "
       f"({len(gears)} gears)")
    pr("# field rows: p | tooth L at r_L, R at r_R (signed residues) | ord+-(3 mod p) with sign, ord(3 mod p) | row")
    first = {}
    for p in gears:
        inv = pow(N, -1, p)
        s, sg = ordpm(3, p)
        o = ordp(3, p)
        # tooth return check: after s scales the tooth set is the same (sg = -1 exchanges the members)
        inv_s = pow(N * 3 ** s, -1, p)
        if inv_s % p != (sg * inv) % p:
            bad["return"] += 1
        row = []
        for w in W:
            m = strikes(N, p, w)
            row.append(m if m else ".")
            if m and w not in first:
                first[w] = (p, m)
        pr(f"p={p} | L {sres(inv, p)} R {sres(-inv, p)} | ord+- {s} ({'+' if sg == 1 else '-'}1) ord {o} | "
           + "".join(row))
    pr("# columns: w | first gear, member, tooth residue r, turn m (w = r + m p) | or OPEN with the twin pair")
    opens = []
    for w in W:
        tw = isprime(N * w - 1) and isprime(N * w + 1)
        if w in first:
            p, m = first[w]
            r = sres(w, p)
            pr(f"w={w} | {p} {m} r={r} m={(w - r) // p}")
            if tw:
                bad["B1"] += 1
        else:
            pr(f"w={w} | OPEN {N * w - 1} {N * w + 1}")
            opens.append(w)
            if not tw:
                bad["B1"] += 1
    OPEN[j] = opens
    pr(f"# open columns at j = {j}: {len(opens)}: {opens}")
    pr()

pr("## scale steps j -> j + 1")
bad2 = {"rule": 0, "carried": 0, "new beyond": 0, "two-factor": 0, "closed-by-join iff two-prime": 0}
for j in range(1, 5):
    N0, F0, W0, g0 = scale(j)
    N1, F1, W1, g1 = scale(j + 1)
    join = [p for p in g1 if p >= F0]
    # rule
    rule_open = []
    old_open = []
    for w in W1:
        old_hit = any(strikes(N0, p, 3 * w) for p in g0)
        join_hit = any(strikes(N1, p, w) for p in join)
        if not old_hit:
            old_open.append(w)
            if not join_hit:
                rule_open.append(w)
    if rule_open != OPEN[j + 1]:
        bad2["rule"] += 1
    carried = [w // 3 for w in OPEN[j] if w % 3 == 0]
    if not all(c in OPEN[j + 1] for c in carried):
        bad2["carried"] += 1
    new = [w for w in OPEN[j + 1] if w not in carried]
    if not all(3 * w > F0 - 2 for w in new):
        bad2["new beyond"] += 1
    pr(f"# j = {j} -> {j + 1}: F_j = {F0}, F_(j+1) = {F1} = 3 F_j + 2; window of j + 1 = 1..{F1 - 2} = 3w in "
       f"3..{3 * (F1 - 2)}; joining gears {join[0]}..{join[-1]} ({len(join)})")
    pr(f"   carried open columns (w at j -> w / 3 at j + 1): {[(3 * c, c) for c in carried]}")
    pr(f"   new open columns at j + 1 (3w beyond {F0 - 2}): {new}")
    pr(f"   columns left open by the old gears: {len(old_open)}; open after the joining gears: {len(rule_open)}")
    pr("   every old-open column: w | 3w at scale j | left member factorization | right member factorization | "
       "joining gears striking | status")
    for w in old_open:
        facs = []
        two = False
        for mbr in (N1 * w - 1, N1 * w + 1):
            f = factorint(mbr)
            omega = sum(f.values())
            if omega > 2 or min(f) < F0:
                bad2["two-factor"] += 1
            if omega == 2:
                two = True
            facs.append("*".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items())))
        hits = [(p, strikes(N1, p, w)) for p in join if strikes(N1, p, w)]
        closed = bool(hits)
        if closed != two:
            bad2["closed-by-join iff two-prime"] += 1
        pr(f"   w={w} | {3 * w} | {N1 * w - 1} = {facs[0]} | {N1 * w + 1} = {facs[1]} | "
           f"{' '.join(f'{p}{m}' for p, m in hits) if hits else '-'} | {'closed by joining' if closed else 'OPEN'}")
    pr("   joining gears: p | c = p - N_j | teeth at scale j + 1 (L, R) and -(3c)^(-1), (3c)^(-1) | struck columns "
       "of W_(j+1) | of them old-open")
    for p in join:
        c = p - N0
        inv = pow(N1, -1, p)
        tL, tR = sres(inv, p), sres(-inv, p)
        fL, fR = sres(-pow(3 * c, -1, p), p) if c % p else None, sres(pow(3 * c, -1, p), p) if c % p else None
        cols = [w for w in W1 if strikes(N1, p, w)]
        oo = [w for w in cols if w in old_open]
        pr(f"   p={p} | c={c} | L {tL} R {tR} | form {fL} {fR} | {cols} | {oo}")
    pr()
pr("## square columns: N_j w = M^2 (left member (M - 1)(M + 1)), every one in W_j, j = 1..5")
bad3 = 0
for j in range(1, 6):
    N, F, W, gears = scale(j)
    sq = []
    for M in range(2, N):
        if (M * M) % N == 0 and 1 <= M * M // N <= F - 2:
            w = M * M // N
            sq.append((w, M))
            if w in OPEN[j]:
                bad3 += 1
    pr(f"j = {j}: square columns (w, M): {sq}")
pr(f"# square columns that are open: {bad3}")
pr("# exceptions: fields", bad, "scale steps", bad2)
out.close()
