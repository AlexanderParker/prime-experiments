"""Session 41: the transfer automaton over the gears for S_g, with exact safety and capacity safety."""
import math
import sys
from functools import lru_cache

NEXT = {5: 7, 7: 11, 11: 13, 13: 17, 17: 19, 19: 23, 23: 29, 29: 31}


def isprime(n):
    return n >= 2 and all(n % f for f in range(2, math.isqrt(n) + 1))


def run(g):
    H = [h for h in range(5, g + 1) if isprime(h)]
    gp = NEXT[g]
    hi = (gp * gp - g * g) // 6 - 1
    FULL = (1 << hi) - 1

    def strike(h, phi):
        m = 0
        for i in range(1, hi + 1):
            if (phi + 6 * i) % h in (0, 2):
                m |= 1 << (i - 1)
        return m

    ph = [sorted({(r * r) % h for r in range(1, h)}) if h != g else [0] for h in H]
    SM = [[strike(h, p) for p in phs] for h, phs in zip(H, ph)]
    # reachable states per level (level k = after gear H[k])
    levels = []
    cur = {FULL}
    for k in range(len(H)):
        cur = {u & ~m for u in cur for m in SM[k]}
        levels.append(cur)

    @lru_cache(maxsize=None)
    def safe(u, k):  # state u after gear index k (k = -1 before any gear)
        if k == len(H) - 1:
            return u != 0
        return all(safe(u & ~m, k + 1) for m in SM[k + 1])

    def cap(u, k):
        return sum(max(bin(u & m).count("1") for m in SM[j]) for j in range(k + 1, len(H)))

    real_phi = [(g * g) % h for h in H]
    real = []
    u = FULL
    for k, h in enumerate(H):
        u &= ~strike(h, real_phi[k])
        real.append(u)
    out = []
    for k, h in enumerate(H):
        st = levels[k]
        ns = sum(1 for x in st if safe(x, k))
        nc = sum(1 for x in st if bin(x).count("1") > cap(x, k))
        bad_cap = sum(1 for x in st if bin(x).count("1") > cap(x, k) and not safe(x, k))
        out.append((h, len(st), ns, nc, bad_cap))
    first_safe = next((H[k] for k in range(len(H)) if safe(real[k], k)), None)
    first_cap = next((H[k] for k in range(len(H)) if bin(real[k]).count("1") > cap(real[k], k)), None)
    real_sets = [(H[k], sorted(i + 1 for i in range(hi) if (real[k] >> i) & 1), cap(real[k], k)) for k in range(len(H))]
    return H, hi, out, first_safe, first_cap, real_sets, levels, safe, cap, SM


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "t1":
        for g in (5, 7, 11, 13, 17):
            H, hi, out, fs, fc, rs, *_ = run(g)
            print(f"g = {g}: offsets 1..{hi}; per level (gear, reachable states, safe, capacity-safe, capacity-safe but "
                  f"not safe): {out}", flush=True)
            print(f"   real path (gear, U, cap of the remaining gears): {rs}; first safe level {fs}, first capacity-safe "
                  f"level {fc}", flush=True)
    if which == "t2":
        g = 29
        H, hi, out, fs, fc, rs, levels, safe, cap, SM = run(g)
        print(f"g = 29: offsets 1..{hi}; per level (gear, reachable states, safe, capacity-safe, capacity-safe but not "
              f"safe): {out}", flush=True)
        print(f"   real path: {rs}; first safe level {fs}, first capacity-safe level {fc}", flush=True)
        # covering paths: any state on a covering path safe or capacity-safe?
        import itertools
        phs = [sorted({(r * r) % h for r in range(1, h)}) if h != g else [0] for h in H]
        FULL = (1 << hi) - 1
        nbad = 0
        ncov = 0
        for combo in itertools.product(*[range(len(p)) for p in phs]):
            u = FULL
            path = []
            for k in range(len(H)):
                u &= ~SM[k][combo[k]]
                path.append(u)
            if u != 0:
                continue
            ncov += 1
            for k, x in enumerate(path):
                if safe(x, k) or bin(x).count("1") > cap(x, k):
                    nbad += 1
        print(f"   covering paths {ncov}; states on them that are safe or capacity-safe: {nbad}", flush=True)
