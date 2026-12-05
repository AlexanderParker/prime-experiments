"""Session 11: the level ladder (T1) and robust openings (T2)."""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(200000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}
PRV = {P[i + 1]: P[i] for i in range(len(P) - 1)}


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
    return [c for c in range(1, k) if (c * c + 6 * j) % k in (0, 1, 2)]


def level(h, m):
    """Held rows, free rows, U (list of (j, rj)), and for free rows the masks over U per square."""
    r, offs = union(h)
    rows = [k for k in P if 11 <= k <= r[3]]
    free = [k for k in rows if k <= h / m and k != h]
    held = [k for k in rows if k not in free]
    U = [(j, rj) for j, rj in offs
         if not any(k <= rj and (h * h + 6 * j) % k in (0, 1, 2) for k in held)]
    mask = {}
    for k in free:
        mask[k] = {}
        for v in sorted({c * c % k for c in range(1, k)}):
            mv = 0
            for b, (j, rj) in enumerate(U):
                if (v + 6 * j) % k in (0, 1, 2):
                    mv |= 1 << b
            mask[k][v] = mv
    return r, offs, free, held, U, mask


def covers(U, free, mask, limit=12_000_000):
    """True / False, plus the reach set (numpy uint64 array, exact) when built, else None."""
    full = (1 << len(U)) - 1
    size = 1
    for k in free:
        size *= len(mask[k])
    if size <= limit:
        R = np.zeros(1, dtype=np.uint64)
        for k in free:
            vals = np.array(list(mask[k].values()), dtype=np.uint64)
            R = np.unique((R[:, None] | vals[None, :]).ravel())
        return bool((R == np.uint64(full)).any()), R
    # constrained search over (row, square)
    opts = {b: [(k, v) for k in free for v, mv in mask[k].items() if mv >> b & 1] for b in range(len(U))}
    nodes = [0]

    def dfs(cov, used):
        if cov == full:
            return True
        nodes[0] += 1
        if nodes[0] > 3_000_000:
            raise TimeoutError
        best = None
        for b in range(len(U)):
            if cov >> b & 1:
                continue
            av = [o for o in opts[b] if o[0] not in used]
            if best is None or len(av) < len(best):
                best = av
                if not av:
                    return False
        best.sort(key=lambda o: -bin(mask[o[0]][o[1]] & ~cov).count("1"))
        for k, v in best:
            used.add(k)
            if dfs(cov | mask[k][v], used):
                return True
            used.discard(k)
        return False
    try:
        return dfs(0, set()), None
    except TimeoutError:
        return None, None


def smallest_cores(U, R, maxsize=16, maxcores=12):
    """Smallest sets S of U offsets contained in no mask of R: minimum hitting sets of the
    complements U \ M, by iterative deepening, branching on a smallest unhit complement."""
    n = len(U)
    full = np.uint64((1 << n) - 1)
    comps = np.unique(full & ~R)
    for d in range(1, maxsize + 1):
        found = set()

        def dfs(S, Sm, cand):
            if len(found) >= maxcores:
                return
            un = cand[(cand & np.uint64(Sm)) == 0]
            if un.size == 0:
                found.add(tuple(sorted(S)))
                return
            if len(S) == d:
                return
            pc = np.bitwise_count(un)
            c = int(un[int(np.argmin(pc))])
            for b in range(n):
                if c >> b & 1:
                    dfs(S + [b], Sm | (1 << b), un)
        dfs([], 0, comps)
        if found:
            return d, sorted(found)
    return None, []


if which == "t1":
    hs = [q for q in P if 17 <= q <= 400]
    res = {}
    for m in (1, 2, 3, 4):
        nocov, und = [], []
        for h in hs:
            r, offs, free, held, U, mask = level(h, m)
            ok, R = covers(U, free, mask)
            res[(m, h)] = (ok, r, offs, free, U, mask, R)
            if ok is None:
                und.append(h)
            elif not ok:
                nocov.append(h)
        H = max(nocov) if nocov else None
        cov_below = [h for h in hs if H and h < H and h not in nocov and h not in und]
        print(f"m = {m}: no covering choice at {nocov}; H({m}) = {H}; covered below H: {cov_below}; "
              f"undecided: {und}", flush=True)
        for h in nocov:
            ok, r, offs, free, U, mask, R = res[(m, h)]
            if R is None:
                print(f"   h = {h}: no reach set (search only)")
                continue
            s, cores = smallest_cores(U, R)
            print(f"   h = {h} run {r}: free rows {free}; |U| = {len(U)}; smallest core size {s}; "
                  f"cores: " + "; ".join(str([(h * h - 1) // 6 + U[b][0] for b in S]) for S in cores),
                  flush=True)
            if h == H or s == 1 or h in (H,):
                for b in sorted({b for S in cores for b in S}):
                    j, rj = U[b]
                    p = (h * h - 1) // 6 + j
                    needs = []
                    for k in free:
                        C = closing(k, j)
                        needs.append(f"{k}: {C if C else 'island'} (actual {h % k})")
                    print(f"      p = {p} (j = {j}, x = {6 * p + 1}, row {rj}): " + "; ".join(needs))
        # band structure at H
        if H:
            print(f"   band structure at H({m}) = {H}: run {run(H)}, gaps "
                  f"{[run(H)[i + 1] - run(H)[i] for i in range(4)]}, previous prime {PRV[H]}")


def A(k):
    sq = {c * c % k for c in range(1, k)}
    return [a for a in range(k) if all(((a + t) % k == 0) or ((a + t) % k not in sq) for t in range(3))]


if which == "t2":
    Ks = (11, 13, 17, 19, 23)
    for k in Ks:
        Ak = A(k)
        inv6 = pow(6, -1, k)
        print(f"A_{k} = {Ak}; island classes j mod {k}: {sorted((-a * inv6) % k for a in Ak)}")
    have = {K: [] for K in Ks}
    bad_i = bad_ii = bad_iii = 0
    lines = []
    for h in [q for q in P if 41 <= q <= 400]:
        r, offs = union(h)
        for K in Ks:
            rob = []
            for j, rj in offs:
                x = h * h + 6 * j
                p = (x - 1) // 6
                if any(x % k in (0, 1, 2) for k in P if 11 <= k <= rj):
                    continue
                if all(not closing(k, j) for k in P if 11 <= k <= K):
                    rob.append((j, rj))
                    bad_i += any(((-6 * j) % k) not in A(k) for k in P if 11 <= k <= K)
            # (ii): single cores at the level holding rows > K
            rows = [k for k in P if 11 <= k <= r[3]]
            free = [k for k in rows if k <= K and k != h]
            held = [k for k in rows if k not in free]
            U = [(j, rj) for j, rj in offs
                 if not any(k <= rj and (h * h + 6 * j) % k in (0, 1, 2) for k in held)]
            single = [(j, rj) for j, rj in U if all(not closing(k, j) for k in free)]
            bad_ii += single != rob
            if rob:
                have[K].append(h)
                # (iii): covering choice of rows 11..K must not exist
                cov = all(any(closing(k, j) for k in free) for j, rj in U)  # quick necessary test
                bad_iii += cov
                for j, rj in rob:
                    x = h * h + 6 * j
                    cls = ", ".join(f"{k}: a={(-6 * j) % k} x={x % k} h2={h * h % k}"
                                    for k in P if 11 <= k <= K)
                    lines.append(f"K={K} h={h} p={(x - 1) // 6} x={x} j={j} row {rj}: {cls}")
    with open("C:/dev/clean/work/R1/s11_robust.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("(i) robust offsets outside the island classes:", bad_i)
    print("(ii) h, K with robust set != single cores:", bad_ii)
    print("(iii) robust position with every U offset closable by some free row:", bad_iii)
    allh = [q for q in P if 41 <= q <= 400]
    for K in Ks:
        miss = [h for h in allh if h not in have[K]]
        print(f"K = {K}: robust at {len(have[K])} of {len(allh)} h; h without one: {miss if len(miss) < 40 else str(len(miss)) + ' h'}"
              + (f"; h with one: {have[K]}" if len(have[K]) <= 20 else ""))
    print(f"K = 11, h in [200, 397] without one: {[h for h in allh if h >= 200 and h not in have[11]]}")
