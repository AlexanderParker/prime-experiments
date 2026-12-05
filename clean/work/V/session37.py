"""Session 37: line V. Exact failing sets of nonzero squared vectors at g = 5..29, rules R and U, the real vector."""
import math
import sys
from collections import defaultdict

G = [5, 7, 11, 13, 17, 19, 23, 29]
NEXT = {5: 7, 7: 11, 11: 13, 13: 17, 17: 19, 19: 23, 23: 29, 29: 31}
F = {5: 2, 7: 5, 11: 7, 13: 11, 17: 18, 19: 25, 23: 34, 29: 43}


def isprime(n):
    if n < 2:
        return False
    for f in range(2, math.isqrt(n) + 1):
        if n % f == 0:
            return False
    return True


def gears(g):
    return [h for h in range(5, g + 1) if isprime(h)]


def mask(h, phi, lo, hi):
    m = 0
    for i in range(lo, hi + 1):
        if (phi + 6 * i) % h in (0, 2):
            m |= 1 << (i - lo)
    return m


def failing(g, hi, collect=False):
    """count nonzero squared vectors whose strikes cover [1, hi]; optionally list them"""
    full = (1 << hi) - 1
    states = {0: [()]} if collect else {0: 1}
    for h in gears(g):
        sq = sorted({(r * r) % h for r in range(1, h)})
        new = defaultdict(list) if collect else defaultdict(int)
        for mk, v in states.items():
            for phi in sq:
                m2 = mk | mask(h, phi, 1, hi)
                if collect:
                    new[m2].extend(t + (phi,) for t in v)
                else:
                    new[m2] += v
        states = new
    if collect:
        return states.get(full, [])
    return states.get(full, 0), sum(states.values())


for g in G:
    gp = NEXT[g]
    L = (gp * gp - g * g) // 6
    nf1, tot = failing(g, L - 1)
    nf2, _ = failing(g, L)
    # rule U: an offset in [1, L-1] blind to every gear for every nonzero squared vector
    U = []
    for i in range(1, L):
        ok = True
        for h in gears(g):
            sq = {(r * r) % h for r in range(1, h)}
            if (-6 * i) % h in sq or (2 - 6 * i) % h in sq:
                ok = False
                break
        if ok:
            U.append(i)
    # real vector
    real_blind = [i for i in range(1, L + 1) if all((g * g + 6 * i) % h not in (0, 2) for h in gears(g))]
    twins = [i for i in range(1, L) if isprime(g * g + 6 * i - 2) and isprime(g * g + 6 * i)]
    R = L - 1 >= F[g]
    print(f"g = {g}: L = {L}; vectors {tot}; failing on [1, L-1]: {nf1}, on [1, L]: {nf2}; R applies: {R}; U offsets "
          f"{U[:6]}; real vector blind offsets {real_blind} (square column blind: {L in real_blind}); twins at "
          f"{twins}; blind on [1, L-1] = twins: {[i for i in real_blind if i < L] == twins}", flush=True)
    if g == 17:
        fl = failing(g, L - 1, collect=True)
        hs = gears(g)
        roots = []
        for vec in fl:
            roots.append(tuple(min(r for r in range(1, h) if (r * r) % h == phi) for h, phi in zip(hs, vec)))
        print(f"   g = 17 failing vectors on [1, 11] as smallest roots (r_5, r_7, r_11, r_13, r_17): {roots}", flush=True)
        fl12 = failing(g, L, collect=True)
        print(f"   of them failing on [1, 12] too: {len(fl12)}", flush=True)

print("T3: the real-shaped family S_g (phi_h nonzero square for h < g, phi_g = 0)", flush=True)
for g in G:
    gp = NEXT[g]
    L = (gp * gp - g * g) // 6
    hi = L - 1
    full = (1 << hi) - 1
    states = {mask(g, 0, 1, hi): 1}
    for h in gears(g)[:-1]:
        sq = sorted({(r * r) % h for r in range(1, h)})
        new = defaultdict(int)
        for mk, v in states.items():
            for phi in sq:
                new[mk | mask(h, phi, 1, hi)] += v
        states = new
    nf = states.get(full, 0)
    tot = sum(states.values())
    U = []
    for i in range(1, L):
        if (6 * i) % g in (0, 2):
            continue
        if all(not ((-6 * i) % h in {(r * r) % h for r in range(1, h)} or (2 - 6 * i) % h in
                    {(r * r) % h for r in range(1, h)}) for h in gears(g)[:-1]):
            U.append(i)
    print(f"g = {g}: S_g vectors {tot}, failing on [1, L-1] {nf}; U offsets {U[:6]}", flush=True)
