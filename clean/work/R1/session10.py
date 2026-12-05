"""Session 10: phase law, pinned covering and cores (T1); small rows for h in 41..400 (T2)."""
import sys
from collections import Counter
from itertools import combinations

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(200000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def frame_open(p):
    x = 6 * p + 1
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


def run(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r


def union(h):
    r = run(h)
    J = (r[4] ** 2 - h * h) // 6
    offs = []
    for j in range(J):
        x = h * h + 6 * j
        if frame_open((x - 1) // 6):
            offs.append((j, max(q for q in r[:4] if q * q <= x)))
    return r, offs


def closing(k, j):
    """C_k(j): phases c = h mod k for which row k strikes offset j."""
    return [c for c in range(k) if (c * c + 6 * j) % k in (0, 1, 2)]


def struck_direct(k, h, j):
    p = (h * h - 1) // 6 + j
    return p % k == 0 or (6 * p - 1) % k == 0 or (6 * p + 1) % k == 0


def masks(h, r, offs, rows):
    """mask[k][v] over v = h^2 mod k (nonzero squares; 0 for k = h)."""
    out = {}
    for k in rows:
        dom = [0] if k == h else sorted({c * c % k for c in range(1, k)})
        out[k] = {}
        for v in dom:
            m = 0
            for b, (j, rj) in enumerate(offs):
                if k <= rj and (v + 6 * j) % k in (0, 1, 2):
                    m |= 1 << b
            out[k][v] = m
    return out


def reach(free, mask):
    R = {0}
    for k in free:
        R = {m | mv for m in R for mv in mask[k].values()}
    return R


if which == "t1":
    bad = 0
    tot = 0
    for h in [q for q in P if 11 <= q <= 400]:
        r = run(h)
        for k in [q for q in P if h / 2 < q <= r[3]]:
            tot += 1
            bad += (h * h) % k != ((h - k) ** 2) % k
    print(f"phase law: {tot} (h, band row) pairs, mismatches {bad}")

    for h in (17, 19, 29):
        r, offs = union(h)
        rows = [k for k in P if 11 <= k <= r[3]]
        mask = masks(h, r, offs, rows)
        full = (1 << len(offs)) - 1
        free = [k for k in rows if k < h]
        pin = 0
        for k in rows:
            if k >= h:
                pin |= mask[k][(h * h) % k]
        out = []

        def rec(i, m, vec):
            if i == len(free):
                if m == full:
                    out.append(tuple(vec))
                return
            for v, mv in mask[free[i]].items():
                vec.append(v)
                rec(i + 1, m | mv, vec)
                vec.pop()
        rec(0, pin, [])
        act = tuple((h * h) % k for k in free)
        print(f"h = {h}, rows above h pinned (free rows {free}): covering vectors {len(out)}")
        for vec in sorted(out, key=lambda v: sum(a != b for a, b in zip(v, act))):
            ch = [f"{k}: {a} -> {b}" for k, a, b in zip(free, act, vec) if a != b]
            print(f"   distance {len(ch)}: " + ", ".join(ch))

    for h in (17, 19, 23, 29, 31, 37):
        r, offs = union(h)
        rows = [k for k in P if 11 <= k <= r[3]]
        mask = masks(h, r, offs, rows)
        free = [k for k in rows if k <= h / 2]
        band = [k for k in rows if k > h / 2]
        pin = 0
        for k in band:
            pin |= mask[k][(h * h) % k]
        U1 = [b for b in range(len(offs)) if not pin >> b & 1]
        R = reach(free, mask)
        Um = sum(1 << b for b in U1)
        Rm = {m & Um for m in R}
        cov = sum(1 for m in Rm if m == Um)
        # count covering vectors (over squares) for the free rows
        ncov = 0
        if free:
            from itertools import product
            for vec in product(*[list(mask[k].values()) for k in free]):
                m = 0
                for mv in vec:
                    m |= mv
                ncov += (m & Um) == Um
        else:
            ncov = 1 if not U1 else 0

        def coverable(S):
            sm = sum(1 << b for b in S)
            return any(m & sm == sm for m in Rm)
        minimal = []
        for size in range(1, len(U1) + 1):
            for S in combinations(U1, size):
                if not coverable(S) and all(coverable(T) for T in combinations(S, size - 1)):
                    minimal.append(S)
            if size >= 4 and minimal:
                break
        smin = min(len(S) for S in minimal) if minimal else None
        print(f"\nh = {h}, run {r}, rows above h/2 pinned; free rows {free}; frame-open offsets "
              f"{len(offs)}; U1 (band leaves open) {len(U1)}: "
              f"{[(offs[b][0], (h*h + 6*offs[b][0] - 1)//6) for b in U1]}; covering vectors {ncov}")
        print(f"  minimal uncloseable sets (cores), smallest size {smin}: "
              + "; ".join(str([offs[b][0] for b in S]) for S in minimal[:30])
              + (f" ... ({len(minimal)} in all)" if len(minimal) > 30 else ""))
        core_offs = sorted({b for S in minimal if len(S) == smin for b in S}) if minimal else []
        for b in core_offs:
            j, rj = offs[b]
            p = (h * h - 1) // 6 + j
            needs = []
            for k in [q for q in rows if q <= rj]:
                C = [c for c in closing(k, j) if c != 0 or k == h]
                tag = "free" if k <= h / 2 else "band"
                if C:
                    needs.append(f"{k}({tag}) needs h mod k in {C}, actual {h % k}")
                else:
                    needs.append(f"{k}({tag}) island")
            print(f"  core offset j = {j} (p = {p}, row {rj}):")
            for s_ in needs:
                print("     " + s_)

elif which == "t2":
    lines = []
    nocover = []
    rule_bad = 0
    rule_tot = 0
    surv_bad = 0
    stat = {"surv": Counter(), "closed": Counter()}
    perh = []
    for h in [q for q in P if 41 <= q <= 400]:
        r, offs = union(h)
        rows = [k for k in P if 11 <= k <= r[3]]
        band = [k for k in rows if k > h / 2]
        small = [k for k in rows if k <= h / 2]
        U1 = []
        for j, rj in offs:
            if not any(k <= rj and (h * h + 6 * j) % k in (0, 1, 2) for k in band):
                U1.append((j, rj))
        opts = {}
        for j, rj in U1:
            opts[j] = [(k, c) for k in small for c in closing(k, j) if c != 0]
        # covering existence by search
        order = sorted(opts, key=lambda j: len(opts[j]))

        def dfs(i, asg):
            if i == len(order):
                return True
            j = order[i]
            if any(asg.get(k) is not None and (asg[k] * asg[k] + 6 * j) % k in (0, 1, 2) for k in asg):
                return dfs(i + 1, asg)
            for k, c in opts[j]:
                if k in asg:
                    continue
                asg[k] = c
                if dfs(i + 1, asg):
                    return True
                del asg[k]
            return False
        # sufficient: a matching of offsets to distinct small rows that can close them
        match = {}

        def aug(j, seen):
            for k in {k for k, c in opts[j]}:
                if k in seen:
                    continue
                seen.add(k)
                if k not in match or aug(match[k], seen):
                    match[k] = j
                    return True
            return False
        matched = sum(aug(j, set()) for j in opts)
        idx = {j: b for b, j in enumerate(opts)}
        cl = {}
        for j in opts:
            for k, c in opts[j]:
                cl[(k, c)] = cl.get((k, c), 0) | (1 << idx[j])
        fullU = (1 << len(opts)) - 1
        nodes = [0]

        def dfs2(cov, used):
            if cov == fullU:
                return True
            nodes[0] += 1
            if nodes[0] > 2_000_000:
                raise TimeoutError
            best = None
            for j in opts:
                if cov >> idx[j] & 1:
                    continue
                av = [(k, c) for k, c in opts[j] if k not in used]
                if best is None or len(av) < len(best):
                    best = av
                    if not av:
                        return False
            best.sort(key=lambda o: -bin(cl[o] & ~cov).count("1"))
            for k, c in best:
                used.add(k)
                if dfs2(cov | cl[(k, c)], used):
                    return True
                used.discard(k)
            return False
        try:
            ok = dfs2(0, set())
        except TimeoutError:
            ok = None
        print(h, len(U1), matched, ok, flush=True)
        if not ok:
            nocover.append(h)
        surv = []
        for j, rj in U1:
            for k in small:
                rule_tot += 1
                rule_bad += ((h % k) in closing(k, j)) != struck_direct(k, h, j)
            if not any((h % k) in closing(k, j) for k in small):
                surv.append(j)
        direct = [j for j, rj in offs
                  if not any(struck_direct(k, h, j) for k in P if 11 <= k <= rj)]
        surv_bad += surv != direct
        perh.append((h, len(offs), len(U1), len(surv)))
        lines.append(f"h = {h} run {r}: frame-open {len(offs)}, U1 {len(U1)}, survivors {len(surv)}, "
                     f"covering choice {'yes' if ok else 'NO'}")
        for j, rj in U1:
            isl = sum(1 for k in small if not [c for c in closing(k, j) if c])
            sizes = Counter(len([c for c in closing(k, j) if c]) for k in small)
            key = "surv" if j in surv else "closed"
            stat[key][isl] += 1
            if j in surv:
                p = (h * h - 1) // 6 + j
                lines.append(f"  survivor j = {j} (p = {p}): islands {isl} of {len(small)} small rows; "
                             f"|C| sizes {dict(sorted(sizes.items()))}")
                for k in small:
                    C = [c for c in closing(k, j) if c]
                    lines.append(f"     k = {k}: closing h mod k {C}, actual {h % k}")
    with open("C:/dev/clean/work/R1/s10_small.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("h with no covering choice (41..397):", nocover)
    print(f"rule mismatches {rule_bad} of {rule_tot}; survivor-list mismatches with direct sieve {surv_bad}")
    print("per h (h, frame-open, U1, survivors):", perh)
    print("islands per offset, survivors:", dict(sorted(stat["surv"].items())))
    print("islands per offset, closed U1 offsets:", dict(sorted(stat["closed"].items())))

if which == "t3":
    status = {}  # p -> set of survivor flags over runs containing p in U1
    incons = 0
    marg = {k: Counter() for k in (11, 13, 17, 19, 23)}
    isl = {k: Counter() for k in (11, 13, 17, 19, 23)}  # (kind, island) counts
    for h in [q for q in P if 41 <= q <= 400]:
        r, offs = union(h)
        rows = [k for k in P if 11 <= k <= r[3]]
        band = [k for k in rows if k > h / 2]
        small = [k for k in rows if k <= h / 2]
        for j, rj in offs:
            if any(k <= rj and (h * h + 6 * j) % k in (0, 1, 2) for k in band):
                continue
            x = h * h + 6 * j
            p = (x - 1) // 6
            sv = not any(x % k in (0, 1, 2) for k in small)
            status.setdefault(p, set()).add(sv)
            for k in isl:
                if k <= h / 2:
                    island = not [c for c in closing(k, j) if c]
                    isl[k][("surv" if sv else "closed", island)] += 1
                    if sv:
                        marg[k][x % k] += 1
    incons = sum(1 for s_ in status.values() if len(s_) > 1)
    multi = sum(1 for p, s_ in status.items())
    print(f"(a) positions met in U1 of some run: {multi}; with different survivor status across runs: {incons}")
    for k in marg:
        miss = [u for u in range(3, k) if marg[k][u] == 0]
        bad = [u for u in (0, 1, 2) if marg[k][u]]
        print(f"(b) k = {k}: survivors' x mod k counts {dict(sorted(marg[k].items()))}; values 3..k-1 missing {miss}; 0..2 present {bad}")
    for k in isl:
        c = isl[k]
        s1 = c[("surv", True)] / max(1, c[("surv", True)] + c[("surv", False)])
        s0 = c[("closed", True)] / max(1, c[("closed", True)] + c[("closed", False)])
        print(f"(c) k = {k}: island share survivors {s1:.3f} ({c[('surv', True)]} of {c[('surv', True)] + c[('surv', False)]}), "
              f"closed {s0:.3f} ({c[('closed', True)]} of {c[('closed', True)] + c[('closed', False)]}), ratio {s1 / s0 if s0 else float('nan'):.2f}")
