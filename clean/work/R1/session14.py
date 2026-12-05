"""Session 14: T1 the first window against the band; T2 does the start matter."""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(30000)
P = [int(x) for x in np.nonzero(ISP)[0]]
PA = np.array(P, dtype=np.int64)
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def run(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r


def frame_open_x(x):
    p = (x - 1) // 6
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


def struck_rows(x, rmax, lo=11):
    """Rows lo <= k <= rmax striking x (x mod k in {0,1,2})."""
    ks = PA[(PA >= lo) & (PA <= rmax)]
    m = x % ks
    return ks[(m <= 2)]


def bounds(r, x0_actual):
    """Offset index where each stretch starts (actual run): j from which row r[i] applies."""
    return [max(0, -(-(q * q - x0_actual) // 6)) for q in r[:4]]


def rowj(r, B, j):
    k = r[0]
    for i in range(4):
        if j >= B[i]:
            k = r[i]
    return k


def first_open(x0, J, r, B):
    for j in range(J):
        x = x0 + 6 * j
        if not frame_open_x(x):
            continue
        if struck_rows(x, rowj(r, B, j)).size == 0:
            return j
    return None


if which == "t1":
    HS = [q for q in P if 17 <= q <= 20000]
    out = open("C:/dev/clean/work/R1/s14_window.txt", "w")
    for T in (30, 60):
        n_h = n_small = 0
        c9_bad = 0
        kind = Counter()
        ext = Counter()
        for h in HS:
            r = run(h)
            J = (r[4] ** 2 - h * h) // 6
            B = bounds(r, h * h)
            jm = first_open(h * h, J, r, B)
            if jm < T:
                continue
            n_h += 1
            offs = [j for j in range(T) if frame_open_x(h * h + 6 * j)]
            rest = []
            per_row = Counter()
            for j in offs:
                x = h * h + 6 * j
                ks = [int(k) for k in struck_rows(x, rowj(r, B, j))]
                small = [k for k in ks if k <= 23]
                big = [k for k in ks if k > 23]
                for k in big:
                    per_row[k] += 1
                    kind["band" if k > h / 2 else "middle"] += 1
                if not small:
                    rest.append((j, big))
                    for k in big:
                        ext["band" if k > h / 2 else "middle"] += 1
            c9_bad += sum(1 for k, c in per_row.items() if k > 6 * T + 2 and c > 1)
            if not rest:
                n_small += 1
            else:
                desc = "; ".join(f"j={j}: " + ", ".join(
                    (f"{k} (D = h - k = {h - k})" if k > h / 2 else f"{k} (h mod k = {h % k})") for k in big)
                    for j, big in rest)
                out.write(f"T={T} h={h} j_min={jm}: rows 11..23 leave {len(rest)} of {len(offs)}: {desc}\n")
        print(f"T = {T}: h with j_min >= T: {n_h} of {len(HS)}; rows 11..23 strike every frame-open offset "
              f"below T at {n_small} ({n_small / n_h:.3f}); C9 exceptions {c9_bad}")
        print(f"   strikes by rows above 23 on window offsets: {dict(kind)}; on offsets rows 11..23 leave: {dict(ext)}")
    out.close()

if which == "t2":
    HS = [q for q in P if 17 <= q <= 20000]
    fam = {"A": [], "B": [], "C": [], "D": []}
    for h in HS:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        B = bounds(r, h * h)
        G = r[4] - h
        # composite n = +-1 mod 6 nearest h
        n = None
        for d in range(1, 200):
            for c in (h - d, h + d):
                if c > 1 and c % 6 in (1, 5) and not ISP[c]:
                    n = c
                    break
            if n:
                break
        starts = {"A": h * h, "B": n * n, "C": h * h + 6 * J, "D": h * h + 6 * (J // 2)}
        for f, x0 in starts.items():
            j0 = first_open(x0, J, r, B)
            fam[f].append((None if j0 is None else j0 / J, h, j0, J, G, n if f == "B" else None))
    allG = {t[1]: t[4] for t in fam["A"]}

    def localmed(h):
        neigh = sorted(g for k, g in allG.items() if 0.9 * h <= k <= 1.1 * h)
        return neigh[len(neigh) // 2]
    tops = {}
    for f, L in fam.items():
        empty = [t[1] for t in L if t[0] is None]
        rat = sorted((t for t in L if t[0] is not None), reverse=True)
        mean = sum(t[0] for t in rat) / len(rat)
        top = rat[:30]
        tops[f] = {t[1] for t in top}
        short = sum(1 for t in top if t[4] <= localmed(t[1]))
        print(f"{f}: empty segments {empty[:20]} ({len(empty)}); mean j0/J {mean:.4f}; max {rat[0][0]:.3f} at h = {rat[0][1]}; "
              f"ratios > 0.3: {sum(1 for t in rat if t[0] > 0.3)}; top 30 with G <= local median: {short}")
        print("   top 10 (ratio, h, j0, J, G" + (", n" if f == "B" else "") + "): "
              + str([(round(t[0], 3), t[1], t[2], t[3], t[4]) + ((t[5],) if f == "B" else ()) for t in top[:10]]))
    for f in "BCD":
        print(f"top-30 h common with A: {f}: {sorted(tops['A'] & tops[f])}")
    # per-h agreement of j0 between families
    for f in "BCD":
        same = sum(1 for a, b in zip(fam["A"], fam[f]) if a[2] == b[2])
        print(f"h with the same j0 in A and {f}: {same}")

if which == "t3":
    HS = [q for q in P if 17 <= q <= 20000]
    res = {f: {} for f in "ABCD"}
    band = {"A": 0, "D": 0}
    for h in HS:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        Bd = bounds(r, h * h)
        n = None
        for d in range(1, 200):
            for c in (h - d, h + d):
                if c > 1 and c % 6 in (1, 5) and not ISP[c]:
                    n = c
                    break
            if n:
                break
        starts = {"A": h * h, "B": n * n, "C": h * h + 6 * J, "D": h * h + 6 * (J // 2)}
        for f, x0 in starts.items():
            res[f][h] = first_open(x0, J, r, Bd) / J
        for f in ("A", "D"):
            x0 = starts[f]
            ks = PA[(PA > h / 2) & (PA <= r[3])]
            for j in range(1, 30):
                x = x0 + 6 * j
                kk = ks[ks <= rowj(r, Bd, j)]
                band[f] += int(((x % kk) <= 2).sum())
    for f in "BCD":
        gt = sum(1 for h in HS if res["A"][h] > res[f][h])
        lt = sum(1 for h in HS if res["A"][h] < res[f][h])
        medA = sorted(res["A"].values())[len(HS) // 2]
        medF = sorted(res[f].values())[len(HS) // 2]
        print(f"A later than {f} at {gt} h, earlier at {lt} (share later {gt / (gt + lt):.3f}); medians A {medA:.4f}, {f} {medF:.4f}")
    print(f"band-row strikes on offsets 1..29 over all h: A (square start) {band['A']}, D (non-square start) {band['D']}, ratio {band['A'] / band['D']:.3f}")
