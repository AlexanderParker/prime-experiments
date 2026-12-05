"""Session 9 tests: covering vectors of four stretches (R.8.1.4, T1, T2) and the window of the
first 30 offsets after h^2 (R.8.1.5, T3)."""
import sys
from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(200000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def s(h):
    return (h * h - 1) // 6


def frame_open(p):
    x = 6 * p + 1
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


def squares(k):
    return sorted({(c * c) % k for c in range(1, k)})


def run4(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r  # h1..h5


def setup(h):
    r = run4(h)
    rows = [k for k in P if 11 <= k <= r[3]]
    J = (r[4] ** 2 - h * h) // 6
    offs = []
    for j in range(J):
        x = h * h + 6 * j
        if frame_open((x - 1) // 6):
            rj = max(q for q in r[:4] if q * q <= x)
            offs.append((j, rj))
    dom = {k: ([0] if k == h else squares(k)) for k in rows}
    # mask[k][v] = bitmask of frame-open offsets row k strikes at residue v
    mask = {}
    for k in rows:
        mask[k] = {}
        for v in dom[k]:
            m = 0
            for b, (j, rj) in enumerate(offs):
                if k <= rj and (v + 6 * j) % k in (0, 1, 2):
                    m |= 1 << b
            mask[k][v] = m
    return r, rows, offs, dom, mask


if which == "t1":
    for h in (17, 19, 29):
        r, rows, offs, dom, mask = setup(h)
        full = (1 << len(offs)) - 1
        space = int(np.prod([len(dom[k]) for k in rows]))
        actual = tuple(h * h % k for k in rows)
        # DP count over rows
        dp = Counter({0: 1})
        for k in rows:
            nd = Counter()
            for m, c in dp.items():
                for v in dom[k]:
                    nd[m | mask[k][v]] += c
            dp = nd
        count = dp[full]
        print(f"=== h = {h}: rows {rows}, frame-open offsets {[(j, (h * h + 6 * j - 1) // 6) for j, _ in offs]},"
              f" vector space {space}, covering vectors {count}")
        am = 0
        for k, v in zip(rows, actual):
            am |= mask[k][v]
        print("  actual vector", dict(zip(rows, actual)), "covers", bin(am).count("1"), "of", len(offs))
        # list covering vectors (enumerate with pruning when count is small enough)
        out = []
        if count <= 200000:
            def rec(i, m, vec):
                if i == len(rows):
                    if m == full:
                        out.append(tuple(vec))
                    return
                # prune: remaining rows' union of masks
                rem = 0
                for k in rows[i:]:
                    for v in dom[k]:
                        rem |= mask[k][v]
                if (m | rem) != full:
                    return
                for v in dom[rows[i]]:
                    vec.append(v)
                    rec(i + 1, m | mask[rows[i]][v], vec)
                    vec.pop()
            rec(0, 0, [])
            fn = f"C:/dev/clean/work/R1/s9_cover_{h}.txt"
            with open(fn, "w") as f:
                f.write("rows " + " ".join(map(str, rows)) + "\n")
                for vec in out:
                    f.write(" ".join(map(str, vec)) + "\n")
            print(f"  listed {len(out)} covering vectors in {fn}")
            # structure: per row, which residues occur in covering vectors
            for i, k in enumerate(rows):
                occ = Counter(vec[i] for vec in out)
                print(f"   row {k}: residues in covering vectors {dict(sorted(occ.items()))}"
                      f" (allowed {dom[k]})")
            # forced: offsets with fewest possible strikers and how they are covered
            for b, (j, rj) in enumerate(offs):
                who = Counter()
                for vec in out:
                    cov = tuple(k for i, k in enumerate(rows) if mask[k][vec[i]] >> b & 1)
                    who[cov] += 1
                p = (h * h + 6 * j - 1) // 6
                print(f"   offset j={j} (p={p}): coverers in covering vectors: "
                      + ", ".join(f"{list(c)}:{n}" for c, n in who.most_common(8)))
            if len(out) <= 60:
                for vec in out:
                    print("   ", dict(zip(rows, vec)))

elif which == "t2":
    for h in (17, 19, 29):
        r = run4(h)
        L = [s(r[i + 1]) - s(r[i]) for i in range(4)]
        bound = 3 * L[0] // 2 + 2
        same = []
        for i, g in enumerate(P):
            if g < 5 or g > bound:
                continue
            rr = P[i:i + 5]
            if [s(rr[t + 1]) - s(rr[t]) for t in range(4)] == L:
                same.append(g)
        print(f"h = {h}: stretch lengths {L}; primes h~ <= {bound} with the same four lengths: {same}")

elif which == "t3":
    T, K = 30, 23
    small = [11, 13, 17, 19, 23]
    # bound: window inside stretch h
    bad = [h for h in P if 5 <= h <= 2000 and s(NXT[h]) - s(h) < T]
    print("primes h <= 2000 whose stretch is shorter than T = 30:", bad)
    # frame classes: start r = s_h mod 210 from h^2 mod 1260
    fcls = sorted({(h * h) % 1260 for h in P if h > 7})
    starts = {c: ((c - 1) // 6) % 210 for c in fcls}
    print("frame classes:", len(fcls))
    sq = {k: squares(k) for k in small}
    total = 0
    Udist = Counter()
    per_frame = {}
    bad_rule = 0
    pattern_classes = defaultdict(int)  # (frame class, U) -> number of residue vectors
    for c in fcls:
        r = starts[c]
        F = [j for j in range(T) if frame_open(r + j)]
        # row k strikes j at residue v
        hit = {k: {v: frozenset(j for j in F if (v + 6 * j) % k in (0, 1, 2)) for v in sq[k]} for k in small}
        cnt = Counter()
        for vec in product(*[sq[k] for k in small]):
            struck = set()
            for k, v in zip(small, vec):
                struck |= hit[k][v]
            U = tuple(j for j in F if j not in struck)
            cnt[U] += 1
        per_frame[c] = (r, F, cnt)
        for U, n in cnt.items():
            Udist[len(U)] += n
            pattern_classes[(c, U)] = n
        total += sum(cnt.values())
        # product rule: classes with U containing S
        for size in range(len(F) + 1):
            for S in combinations(F, size):
                pred = 1
                for k in small:
                    N = {(t - 6 * j) % k for j in S for t in (0, 1, 2)}
                    pred *= sum(1 for v in sq[k] if v not in N)
                actual = sum(n for U, n in cnt.items() if set(S) <= set(U))
                bad_rule += pred != actual
    print("classes enumerated:", total, "; product-rule mismatches:", bad_rule)
    print("|U| distribution over all classes:", dict(sorted(Udist.items())),
          "; share U empty:", Udist[0] / total)
    for c in fcls:
        r, F, cnt = per_frame[c]
        tot = sum(cnt.values())
        print(f" h^2 = {c:4d} mod 1260 (r = {r:3d}): frame-open offsets in window {F}; U patterns "
              + "; ".join(f"{list(U)}: {n}" for U, n in sorted(cnt.items(), key=lambda t: (len(t[0]), t[0])))
              + f"  (of {tot})")
    # rows above 23 striking two offsets of U: C9 distances, and rows 29..181 that can do it
    print("rows 29 <= k <= 182 that can strike both of two window offsets at distance d (C9):")
    for d in range(1, T):
        ks = [k for k in P if 29 <= k <= 6 * T + 2 and
              ((6 * d - 2) * (6 * d - 1) * (6 * d) * (6 * d + 1) * (6 * d + 2)) % k == 0]
        print(f"  d = {d:2d}: {ks}")

if which == "t1b":
    for h in (17, 19, 29):
        r, rows, offs, dom, mask = setup(h)
        full = (1 << len(offs)) - 1
        n = len(rows)
        # suffix feasibility: ok[i] = set of masks from which rows i.. can reach full
        ok = [set() for _ in range(n + 1)]
        ok[n] = {full}
        reach = [set() for _ in range(n + 1)]
        reach[0] = {0}
        for i in range(n):
            reach[i + 1] = {m | mask[rows[i]][v] for m in reach[i] for v in dom[rows[i]]}
        for i in range(n - 1, -1, -1):
            ok[i] = {m for m in reach[i] if any((m | mask[rows[i]][v]) in ok[i + 1] for v in dom[rows[i]])}
        out = []

        def rec(i, m, vec):
            if i == n:
                out.append(tuple(vec))
                return
            for v in dom[rows[i]]:
                m2 = m | mask[rows[i]][v]
                if m2 in ok[i + 1]:
                    vec.append(v)
                    rec(i + 1, m2, vec)
                    vec.pop()
        rec(0, 0, [])
        fn = f"C:/dev/clean/work/R1/s9_cover_{h}.txt"
        with open(fn, "w") as f:
            f.write("rows " + " ".join(map(str, rows)) + "\n")
            for vec in out:
                f.write(" ".join(map(str, vec)) + "\n")
        actual = tuple(h * h % k for k in rows)
        dist = Counter(sum(a != b for a, b in zip(vec, actual)) for vec in out)
        dmin = min(dist)
        near = [vec for vec in out if sum(a != b for a, b in zip(vec, actual)) == dmin]
        print(f"h = {h}: covering vectors {len(out)} (file {fn}); distance from the actual vector:"
              f" {dict(sorted(dist.items()))}")
        print(f"  covering vectors at the minimum distance {dmin} from actual {dict(zip(rows, actual))}:")
        for vec in near:
            ch = {k: (a, b) for k, a, b in zip(rows, actual, vec) if a != b}
            print("    change", ", ".join(f"row {k}: {a} -> {b}" for k, (a, b) in ch.items()))
        # residues each row never takes in a covering vector
        for i, k in enumerate(rows):
            used = {vec[i] for vec in out}
            missing = [v for v in dom[k] if v not in used]
            if missing:
                print(f"  row {k}: residues in no covering vector {missing}")
