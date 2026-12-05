"""Session 82: (K) at q = 31, N = L2 = 115, the 4 phasings with S = |U| + 1 (frame of sessions 73, 74).

Columns x in [1, N]. Row 5 at class a strikes x with (x + a) mod 5 in {1, 4}; row 7 at phase u7 strikes x = u7, u7 + 5
mod 7; U = columns of [1, N] open to rows 5 and 7. Row p > z = 10 at phase v strikes x = v, v + h_p mod p, h_p = 3^-1.
S = sum over p > z of the most columns of U one phase strikes. A cover of U needs total slack (sum of deficits from
the row maxima, plus overlaps) <= S - |U| = 1.

(K): the least sets R of rows above z such that every choice of near-maximal phases for R either uses slack >= 2
inside R, or leaves a column of U that no row of R strikes and no admissible phase of a row outside R strikes.
"""
import itertools

N, z = 115, 10
big = [11, 13, 17, 19, 23, 29, 31]
H = {p: pow(3, -1, p) for p in [7] + big}


def frame(a, u7):
    U = [x for x in range(1, N + 1) if (x + a) % 5 not in (1, 4) and (x - u7) % 7 not in (0, H[7])]
    idx = {x: i for i, x in enumerate(U)}
    masks = {p: [sum(1 << idx[x] for x in U if (x - v) % p in (0, H[p])) for v in range(p)] for p in big}
    mx = {p: max(bin(m).count("1") for m in masks[p]) for p in big}
    return U, masks, mx


def admissible(masks, mx, p, slack):
    return [(v, m) for v, m in enumerate(masks[p]) if bin(m).count("1") >= mx[p] - slack]


def decides(U, masks, mx, R, budget):
    full = (1 << len(U)) - 1
    cand = {p: admissible(masks, mx, p, budget) for p in R}
    for choice in itertools.product(*[cand[p] for p in R]):
        cov, used = 0, 0
        for p, (v, m) in zip(R, choice):
            used += mx[p] - bin(m).count("1") + bin(m & cov).count("1")
            cov |= m
        if used > budget:
            continue
        left = budget - used
        reach = cov
        for p in big:
            if p not in R:
                for v, m in admissible(masks, mx, p, left):
                    reach |= m
        if reach != full:
            continue
        return False, dict((p, v) for p, (v, m) in zip(R, choice))
    return True, None


def witness(U, masks, mx, R, budget):
    """for each admissible choice of R: the reason it fails (slack used, or an unreachable column)"""
    full = (1 << len(U)) - 1
    cand = {p: admissible(masks, mx, p, budget) for p in R}
    out = []
    for choice in itertools.product(*[cand[p] for p in R]):
        cov, used = 0, 0
        for p, (v, m) in zip(R, choice):
            used += mx[p] - bin(m).count("1") + bin(m & cov).count("1")
            cov |= m
        if used > budget:
            out.append((tuple(v for v, m in choice), "slack %d" % used))
            continue
        reach = cov
        for p in big:
            if p not in R:
                for v, m in admissible(masks, mx, p, budget - used):
                    reach |= m
        miss = [U[i] for i in range(len(U)) if not (reach >> i) & 1]
        out.append((tuple(v for v, m in choice), "unreached %s" % miss))
    return out


if __name__ == "__main__":
    tot = 0
    allS = []
    for a in range(5):
        for u7 in range(7):
            U, masks, mx = frame(a, u7)
            allS.append((a, u7, sum(mx.values()) - len(U)))
    print("tally S - |U|:", {d: sum(1 for r in allS if r[2] == d) for d in sorted({r[2] for r in allS})})
    four = [(a, u7) for a, u7, d in allS if d == 1]
    print("phasings with S = |U| + 1:", four)
    # the reflection x -> N + 1 - x
    for a, u7 in four:
        U, masks, mx = frame(a, u7)
        Ur = sorted(N + 1 - x for x in U)
        img = [(b, w) for b in range(5) for w in range(7) if frame(b, w)[0] == Ur]
        print(f"(a {a}, u7 {u7}): |U| {len(U)}, S {sum(mx.values())}, maxima {[mx[p] for p in big]}, "
              f"phases at max {[sum(1 for m in masks[p] if bin(m).count('1') == mx[p]) for p in big]}, "
              f"admissible {[len(admissible(masks, mx, p, 1)) for p in big]}, mirror image {img}")
    for a, u7 in four:
        U, masks, mx = frame(a, u7)
        found = []
        for k in range(1, len(big) + 1):
            for R in itertools.combinations(big, k):
                if any(set(F) <= set(R) for F in found):
                    continue
                if decides(U, masks, mx, R, 1)[0]:
                    found.append(R)
        sizes = sorted({len(F) for F in found})
        least = [F for F in found if len(F) == sizes[0]]
        print(f"(a {a}, u7 {u7}): minimal deciding sets by size {[(s, sum(1 for F in found if len(F) == s)) for s in sizes]}")
        print("   least:", least)
        for F in least:
            print("   ", F, witness(U, masks, mx, F, 1))
        # single rows: which near-max phases of each row are compatible with some cover of everything else? none.
