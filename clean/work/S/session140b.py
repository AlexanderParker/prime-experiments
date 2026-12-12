"""Session 140: the walk read by depth, base left out.

depth d(a) of a prime to 6, a != +-1: the largest j with a = +-1 mod N_j = 2 * 3^(j+1), that is v_3(a^2 - 1) - 1.
From a prime p (a tower prime or a gear) the walk steps to a gear of its slot s = 2 - p*; it ends when the slot is
prime (the column of the current prime is then a twin column, of level d(current prime)).

S   composite slots of the windows k = 1..4: gears with depths, least and greatest depth; D1, D2, D3 on each.
W   every walk from the composite-slot tower primes of the windows k = 1..3, with the level at each step, in full;
    k = 4: the chains of levels with their counts; the instance r = 19,123,127 (k = 6).
D4  every step of these walks: |s| < F_d^2 (d the depth of the current prime) gives a strict drop.
D5  least instances of 'stays' and 'rises' (all primes from 5 up); the end levels by starting level.
G   the peer's observations: no gear of depth k or more in a composite window slot; two-gear third kind B has the
    depth of the small gear; composite slots by greatest depth.
H5  (i) the floor-cell stops k = 1..12 and their first steps; (iii) the two-gear third kind B: depth, window of its
    own level, kind there.
R   the rows in hand with a composite slot (144): walks as chains of levels; D1..D4 on every slot met.
DL  on the 93 floor-stop rows: slot gears of depth d that are rows of the same base at level d.
X2  table X of session 139 in the direct reading: per base and leg, levels 1 and 2, floor stops and twin tower primes
    left by the seven fixed-square laws.
"""
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from sympy import factorint, isprime, primerange

OUT = "C:/dev/clean/work/S/session140b_out.txt"
LIMIT = 3_000_000
KMAX = 14


def Nk(k):
    return 2 * 3 ** (k + 1)


def Fk(k):
    return Nk(k) - 1


def depth(a):
    m = a * a - 1
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def v3(x):
    v = 0
    while x % 3 == 0:
        x //= 3
        v += 1
    return v


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


def leg(a, p):
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def tc(x):
    return x * x * x - 3 * x


@lru_cache(maxsize=None)
def gears_of(n):
    return tuple(sorted((p, e) for p, e in factorint(abs(n)).items()))


@lru_cache(maxsize=None)
def walks(p):
    """All walks from prime p: tuples of primes ending at a prime whose slot is prime."""
    s = slot(p)
    if isprime(abs(s)):
        return ((p,),)
    out = []
    for g, _ in gears_of(s):
        for w in walks(g):
            out.append((p,) + w)
    return tuple(out)


STATS = dict(d1=0, d1e=0, d2=0, d2e=0, d3=0, d3e=0, d4=0, d4e=0, stay=0, rise=0, d5c=0, d5ce=0)


def check_slot(p):
    """D1, D2, D3 on the slot of prime p (composite slot)."""
    s = slot(p)
    D = depth(p)
    x = (1 - rstar(p)) // 6
    STATS["d3"] += 1
    if not (depth(s) == D and v3(x) == D):
        STATS["d3e"] += 1
    gl = [depth(g) for g, e in gears_of(s) for _ in range(e)]
    dmin = min(gl)
    STATS["d1"] += 1
    if dmin > D or (dmin < D and gl.count(dmin) < 2):
        STATS["d1e"] += 1
    if len(gl) == 2:
        STATS["d2"] += 1
        a, b = sorted(gl)
        if not (a == b or (a == D and b > D)):
            STATS["d2e"] += 1
        if a == D and b > D:
            STATS["d5c"] += 1
    return gl


def check_steps(w):
    for i in range(len(w) - 1):
        p, g = w[i], w[i + 1]
        d, dg = depth(p), depth(g)
        s = slot(p)
        STATS["d4"] += 1
        if abs(s) < Fk(d) ** 2 and dg >= d:
            STATS["d4e"] += 1
        if dg == d:
            STATS["stay"] += 1
        elif dg > d:
            STATS["rise"] += 1


def chain_str(w):
    return " -> ".join(f"{p}({depth(p)})" for p in w) + f" [end {depth(w[-1])}]"


def window(k):
    N, F = Nk(k), Fk(k)
    return [r for r in primerange(5, F * F) if r % N in (1, N - 1)]


def main():
    out = []
    pr = out.append
    pr("# Session 140: the walk read by depth, base left out")
    pr("")
    # ---------------- S
    greatest = {}
    gexc = 0
    b_info = []
    for k in (1, 2, 3, 4):
        F = Fk(k)
        rows = []
        for r in window(k):
            s = slot(r)
            if isprime(abs(s)):
                continue
            gl = check_slot(r)
            fz = gears_of(s)
            kind = "floor" if all(g < F for g, _ in fz) else "third"
            if max(gl) >= k:
                gexc += 1
            greatest.setdefault(k, Counter())[max(gl)] += 1
            if sum(e for _, e in fz) == 2 and kind == "third":
                g_small = min(g for g, _ in fz)
                B = max(g for g, _ in fz)
                b_info.append((k, r, s, g_small, depth(g_small), B, depth(B)))
            rows.append((r, s, fz, kind, gl))
        pr(f"## S: composite slots of the window of level {k} (F_k = {F}): {len(rows)}")
        pr("")
        pr("| r | d(r) | slot | gears:depth | kind | least | greatest |")
        pr("|---|---|---|---|---|---|---|")
        for (r, s, fz, kind, gl) in rows:
            gd = " ".join(f"{g}^{e}:{depth(g)}" if e > 1 else f"{g}:{depth(g)}" for g, e in fz)
            pr(f"| {r} | {depth(r)} | {s} | {gd} | {kind} | {min(gl)} | {max(gl)} |")
        pr("")
        pr(f"level {k}: composite slots by greatest depth: {dict(sorted(greatest[k].items()))}")
        pr("")
    pr(f"G: gears of depth k or more in a composite window slot: {gexc}")
    two = Counter(k for (k, *_ ) in b_info)
    same = Counter(k for (k, r, s, g, dg, B, dB) in b_info if dg == dB)
    pr(f"G: two-gear third kind per level: {dict(two)}; B of the depth of the small gear: {dict(same)}")
    pr("")
    # ---------------- W
    endstat = Counter()
    e_exc = 0
    for k in (1, 2, 3, 4):
        pr(f"## W: walks from the composite-slot tower primes of the window of level {k}")
        pr("")
        chains = Counter()
        for r in window(k):
            if isprime(abs(slot(r))):
                continue
            ws = walks(r)
            if k <= 3:
                pr(f"r = {r}, d = {depth(r)}, slot {slot(r)}: {len(ws)} walks")
            for w in ws:
                check_steps(w)
                for p in w[:-1]:
                    check_slot(p)
                lv = tuple(depth(p) for p in w)
                chains[lv] += 1
                e = lv[-1]
                endstat[(k, lv[0], e)] += 1
                if e >= lv[0] and not any(lv[i + 1] >= lv[i] for i in range(len(lv) - 1)):
                    e_exc += 1
                if k <= 3:
                    pr(f"  {chain_str(w)}")
        pr("")
        pr(f"level {k}: chains of levels (start, ..., end) with counts:")
        for c, m in sorted(chains.items()):
            pr(f"  {c}: {m}")
        pr("")
    pr("End levels by window level and starting level: (k, d(r), e): count")
    for key in sorted(endstat):
        pr(f"  {key}: {endstat[key]}")
    pr(f"E: walks ending at or above the starting level with no stay or rise on the way: {e_exc}")
    pr("")
    r6 = 4373 ** 2 - 2
    pr(f"## The instance k = 6: r = {r6}, prime {isprime(r6)}, r mod N_6 = {r6 % Nk(6)} (N_6 = {Nk(6)}), depth "
       f"{depth(r6)}, slot {slot(r6)} = {gears_of(slot(r6))}")
    for w in walks(r6):
        check_steps(w)
        for p in w[:-1]:
            check_slot(p)
        pr(f"  {chain_str(w)}")
    x6 = (1 - rstar(4373)) // 6
    pr(f"  column of 4373: {x6} (level {v3(x6)}), other member {slot(4373)} = {gears_of(slot(4373))}")
    pr("")
    # ---------------- D5 least instances
    stays = rises = None
    for r in primerange(5, 100000):
        s = slot(r)
        if isprime(abs(s)):
            continue
        d = depth(r)
        ds = [depth(g) for g, _ in gears_of(s)]
        if stays is None and d in ds:
            stays = (r, d, s, gears_of(s))
        if rises is None and max(ds) > d:
            rises = (r, d, s, gears_of(s))
        if stays and rises:
            break
    pr(f"## D5: least 'stays': r = {stays[0]}, level {stays[1]}, slot {stays[2]} = {stays[3]}")
    pr(f"## D5: least 'rises': r = {rises[0]}, level {rises[1]}, slot {rises[2]} = {rises[3]}, depths "
       f"{[depth(g) for g, _ in rises[3]]}")
    pr("")
    # ---------------- H5 (i)
    pr("## H5 (i): the floor-cell stops and their first steps")
    pr("")
    pr("| k | family | r | slot | gear | its column | level | partner (its slot) | partner prime: walk ends at once |")
    pr("|---|---|---|---|---|---|---|---|---|")
    for k in range(1, 13):
        a = 2 * 3 ** k
        fams = [("A1", -(a - 1) * (a + 1), [a - 1, a + 1]), ("A2", -(2 * a - 1) * (2 * a + 1), [2 * a - 1, 2 * a + 1]),
                ("A3", (a - 1) * (2 * a - 1), [a - 1, 2 * a - 1]), ("A4", (a + 1) * (2 * a + 1), [a + 1, 2 * a + 1])]
        for nm, s, factors in fams:
            r = 2 - s if s < 0 else s - 2
            if not isprime(r):
                continue
            for f in factors:
                for g, _ in gears_of(f):
                    x = (1 - rstar(g)) // 6
                    ps = slot(g)
                    pr(f"| {k} | {nm} | {r} | {s} | {g} | {x} | {v3(x)} | {ps} | {isprime(abs(ps))} |")
    pr("")
    # ---------------- H5 (iii)
    pr("## H5 (iii): two-gear third-kind slots of the windows: B, its depth d, B < F_d^2, B's kind at level d")
    pr("")
    pr("| k | r | slot | small gear (depth) | B (depth) | B < F_d^2 | kind of B at level d |")
    pr("|---|---|---|---|---|---|---|")
    inw = Counter()
    for (k, r, s, g, dg, B, dB) in b_info:
        d = dB
        sb = slot(B)
        if isprime(abs(sb)):
            kb = "twin"
        else:
            kb = "floor" if all(q < Fk(d) for q, _ in gears_of(sb)) else "third"
        w = B < Fk(d) ** 2
        inw[(k, w, kb)] += 1
        pr(f"| {k} | {r} | {s} | {g} ({dg}) | {B} ({dB}) | {w} | {kb} |")
    pr("")
    pr(f"counts (k, B in window of its level, kind): {dict(sorted(inw.items()))}")
    pr("")
    # ---------------- R, DL
    primes = np.array(list(primerange(5, LIMIT)), dtype=np.int64)
    allrows = []
    for n in range(1, 13):
        x = (6 * n) % primes
        for k in range(1, KMAX + 1):
            x = ((x * x) % primes * x - 3 * x) % primes
            for r in primes[x == primes - 1]:
                allrows.append((n, int(r), k, 1))
            for r in primes[x == 1]:
                allrows.append((n, int(r), k, -1))
    allrows.sort()
    pr(f"## R: rows in hand with a composite slot (bases 1..12, below {LIMIT}, levels 1..{KMAX})")
    pr("")
    ncomp = 0
    dl_yes = Counter()
    dl_no = Counter()
    dl_rows = Counter()
    rowend = Counter()
    for (n, r, k, L) in allrows:
        s = slot(r)
        if isprime(abs(s)):
            continue
        ncomp += 1
        check_slot(r)
        ws = walks(r)
        lvs = Counter()
        for w in ws:
            check_steps(w)
            for p in w[:-1]:
                check_slot(p)
            lv = tuple(depth(p) for p in w)
            lvs[lv] += 1
            rowend[(k, lv[-1])] += 1
        fz = gears_of(s)
        kind = "floor" if all(g < Fk(k) for g, _ in fz) else "third"
        pr(f"base {n}, r = {r}, level {k}, leg {'+' if L == 1 else '-'}, d(r) = {depth(r)}, slot {s} = "
           f"{' * '.join(f'{g}^{e}' if e > 1 else str(g) for g, e in fz)} ({kind}); {len(ws)} walks; chains: "
           + "; ".join(f"{c} x{m}" for c, m in sorted(lvs.items())))
        if kind == "floor":
            yes = no = 0
            for g, _ in fz:
                d = depth(g)
                X = 6 * n
                t = X
                for _ in range(d):
                    t = tc(t)
                isrow = (t + 1) % g == 0 or (t - 1) % g == 0
                if isrow:
                    dl_yes[d] += 1
                    yes += 1
                else:
                    dl_no[d] += 1
                    no += 1
            dl_rows["all" if no == 0 else ("none" if yes == 0 else "some")] += 1
    pr("")
    pr(f"rows with a composite slot: {ncomp}")
    pr(f"end levels of the walks from the rows, (row level, end level): {dict(sorted(rowend.items()))}")
    pr("")
    pr(f"## DL: slot gears (distinct) of the floor-stop rows that are rows of the same base at their depth: "
       f"{sum(dl_yes.values())} {dict(sorted(dl_yes.items()))}; not: {sum(dl_no.values())} "
       f"{dict(sorted(dl_no.items()))}; rows: {dict(dl_rows)}")
    pr("")
    # ---------------- X2
    pr("## X2: table X of session 139 in the direct reading (character of each fixed square against its law)")
    pr("")
    pr("| base | level | leg | floor stops left / total | twin tower primes left / total |")
    pr("|---|---|---|---|---|")
    rng = defaultdict(list)
    for n in range(1, 13):
        X = 6 * n
        for k in (1, 2):
            y = X
            for _ in range(k - 1):
                y = tc(y)
            for L in (1, -1):
                nums = {"a": X + 2, "b": X - 2, "c": y * (3 * y - L)}
                cnt = Counter()
                tot = Counter()
                for r in window(k):
                    s = slot(r)
                    if isprime(abs(s)):
                        kind = "twin"
                    elif all(g < Fk(k) for g, _ in gears_of(s)):
                        kind = "floor"
                    else:
                        continue
                    vals = {"a": 1 if L == 1 else leg(3, r), "b": leg(-3, r) if L == 1 else leg(-1, r), "c": 1}
                    ok = True
                    for mask in range(1, 8):
                        sub = [ch for i, ch in enumerate("abc") if mask >> i & 1]
                        F = math.prod(nums[ch] for ch in sub)
                        V = math.prod(vals[ch] for ch in sub)
                        if leg(F, r) != V:
                            ok = False
                    tot[kind] += 1
                    if ok:
                        cnt[kind] += 1
                rng[(k, "floor")].append(cnt["floor"])
                rng[(k, "twin")].append(cnt["twin"])
                pr(f"| {n} | {k} | {'+' if L == 1 else '-'} | {cnt['floor']} / {tot['floor']} | "
                   f"{cnt['twin']} / {tot['twin']} |")
    pr("")
    for key in sorted(rng):
        pr(f"level {key[0]}, {key[1]}: left from {min(rng[key])} to {max(rng[key])}")
    pr("")
    pr("## Totals")
    pr("")
    pr(f"D3 (depth of slot = depth of r = level of column): {STATS['d3']} tests, exceptions {STATS['d3e']}")
    pr(f"D1 (least depth <= depth of slot; below it attained twice): {STATS['d1']} tests, exceptions {STATS['d1e']}")
    pr(f"D2 (two gears: equal depths, or one = depth of slot and the other above): {STATS['d2']} tests, exceptions "
       f"{STATS['d2e']}; two-gear slots with one gear rising: {STATS['d5c']}")
    pr(f"D4 (|s| < F_d^2 gives a strict drop): {STATS['d4']} steps, exceptions {STATS['d4e']}; steps that stay: "
       f"{STATS['stay']}, rise: {STATS['rise']}")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("lines", len(out))
    print("\n".join(l for l in out if l.startswith(("D1", "D2", "D3", "D4", "G:", "E:", "## D5", "## DL", "level", "rows with"))))


if __name__ == "__main__":
    main()
