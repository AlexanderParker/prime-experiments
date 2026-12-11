"""Session 105 checks: walks through composite rows; the two legs' trees are one tree.
A row is a signed number d = 1 mod 6 (column y = (1 - d) / 6). A step from d goes to every signed divisor e != 1 of the
mirror slot 2 - d, prime or composite (K66 step_iff_dvd). Landing above R: a row d with |d| and |2 - d| prime and
column |y| > n (the twin pair (6|y| - 1, 6|y| + 1) lies above R = 6n + 2).
Cost of a path: the number of composite rows on it other than the two legs (0 = the prime trees of the two legs).
D1: level 1, least cost to a landing above R, all 55 bases (cost 0 must reproduce the prime-tree reach 39).
D2: level 2, cost 0 for all bases (must reproduce 53), composite search for the bases cost 0 does not reach.
D3: least cost on the newly reached base-levels, and the path.
D4, D5: full level-1 tree: does it contain the base column n; its size (columns up to sign).
"""
import heapq
import sys
import time
from sympy import factorint, isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def signed(q):
    return q if q % 6 == 1 else -q


FAC = {}


def factors(m, limit):
    """Known factorization of |m| (keys may be an unfactored composite part when limit stops sympy)."""
    m = abs(m)
    key = (m, limit)
    if key not in FAC:
        FAC[key] = factorint(m, limit=limit) if limit else factorint(m)
    return FAC[key]


def divisors_from(f):
    ds = [1]
    for p, e in f.items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return [d for d in ds if d > 1]


def steps(d, limit):
    """All signed divisor rows e != 1 of the mirror slot 2 - d."""
    return [signed(q) for q in divisors_from(factors(2 - d, limit))]


def is_landing(d, n):
    y = (1 - d) // 6
    return abs(y) > n and isprime(abs(d)) and isprime(abs(2 - d))


def search(n, Y, limit, max_cost, max_pop, prime_only=False):
    """0-1 / Dijkstra search by cost from the two leg rows; rows with |column| <= n are pruned (K66 walk_col_le).
    Returns (cost, landing row, path) or None, and the number of rows popped."""
    legs = {1 - Y, 1 + Y}
    dist = {}
    par = {}
    heap = []
    for d in legs:
        dist[d] = 0
        par[d] = None
        heapq.heappush(heap, (0, abs(d), d))
    popped = 0
    while heap:
        c, _, d = heapq.heappop(heap)
        if dist.get(d, 1 << 60) < c:
            continue
        popped += 1
        if is_landing(d, n):
            path = []
            e = d
            while e is not None:
                path.append(e)
                e = par[e]
            return (c, d, path[::-1]), popped
        if popped > max_pop:
            return None, popped
        for e in steps(d, limit):
            if abs((1 - e) // 6) <= n:
                continue
            comp = e not in legs and not isprime(abs(e))
            if prime_only and comp:
                continue
            ce = c + (1 if comp else 0)
            if ce > max_cost:
                continue
            if ce < dist.get(e, 1 << 60):
                dist[e] = ce
                par[e] = d
                heapq.heappush(heap, (ce, abs(e), e))
    return None, popped


def full_tree(Y, cap):
    """Full composite tree of the leg rows (closed under mirror and signed divisors), as a set of rows."""
    seen = {1 - Y, 1 + Y}
    stack = list(seen)
    while stack:
        d = stack.pop()
        for e in steps(d, 0):
            if e not in seen:
                seen.add(e)
                stack.append(e)
                if len(seen) > cap:
                    return seen, False
    return seen, True


sys.setrecursionlimit(10000)
twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(twins)}")
stopped = [23, 25, 33, 52, 70, 87, 95, 103, 137, 138, 172, 182, 213, 217, 238, 268]

# Y5 instance: a composite walk that cycles on a mirror pair and never meets a twin member
say(f"Y5: row 25: mirror slot {2 - 25}; row -23: mirror slot {2 - (-23)}; 25 prime {isprime(25)}, 23 prime "
    f"{isprime(23)}, 27 prime {isprime(27)}: the walk 25, -23, 25, ... visits no twin column")

t0 = time.time()
# ---------------- D1, D3 level 1 ----------------
lvl1 = {}
for n in twins:
    Y = T(6 * n)
    r0, _ = search(n, Y, 0, 0, 10 ** 6, prime_only=True)
    r, pops = search(n, Y, 0, 50, 10 ** 6)
    lvl1[n] = (r0, r, pops)
reach0 = [n for n in twins if lvl1[n][0]]
reach = [n for n in twins if lvl1[n][1]]
say(f"D1 level 1: cost-0 reach (prime trees of the two legs): {len(reach0)} of {len(twins)} (gate: 39)")
say(f"D1 level 1: composite-tree reach (= meet, Y3): {len(reach)} of {len(twins)}")
say(f"D1 level 1: not reached: {[n for n in twins if n not in reach]}")
say(f"D1 level 1: stopped bases reached: {[n for n in stopped if n in reach]} "
    f"({sum(1 for n in stopped if n in reach)} of 16)")
new1 = [n for n in reach if n not in reach0]
costs = {}
for n in new1:
    c, d, path = lvl1[n][1]
    costs[c] = costs.get(c, 0) + 1
    say(f"D3 level 1 n={n}: cost {c}, landing pair ({6 * abs((1 - d) // 6) - 1}, {6 * abs((1 - d) // 6) + 1}), "
        f"path {path} (composite: {[e for e in path if not isprime(abs(e))]})")
say(f"D3 level 1: newly reached {len(new1)}; least cost distribution {dict(sorted(costs.items()))}")
say(f"(level 1 done, {time.time() - t0:.1f}s)")

# ---------------- D4, D5 full level-1 trees ----------------
sizes = []
base_in = []
incomplete = []
twin_above = {}
for n in twins:
    Y = T(6 * n)
    S, done = full_tree(Y, 300000)
    cols = {abs((1 - d) // 6) for d in S}
    sizes.append((n, len(cols)))
    if not done:
        incomplete.append(n)
    if n in cols:
        base_in.append(n)
    tw = sorted(abs((1 - d) // 6) for d in S if d != 1 and isprime(abs(d)) and isprime(abs(2 - d)))
    twin_above[n] = (len(set(tw)), len({y for y in tw if y > n}), max(tw) if tw else None)
say(f"D4 level 1: full tree contains the base column n at {len(base_in)} of {len(twins)}: {base_in}")
say(f"D5 level 1: tree sizes (columns up to sign): min {min(s for _, s in sizes)}, max {max(s for _, s in sizes)}, "
    f"median {sorted(s for _, s in sizes)[len(sizes) // 2]}; incomplete (cap 300000): {incomplete}")
say(f"D5 level 1: (n, size): {sizes}")
say(f"D5 level 1: (n, twin columns in tree, above n, largest twin column): "
    f"{[(n,) + twin_above[n] for n in twins]}")
say(f"(full trees done, {time.time() - t0:.1f}s)")

# ---------------- D2 level 2 ----------------
reach20 = []
for n in twins:
    Y = T(T(6 * n))
    r0, _ = search(n, Y, 0, 0, 10 ** 6, prime_only=True)
    if r0:
        reach20.append(n)
say(f"D2 level 2: cost-0 reach (prime trees of the two legs): {len(reach20)} of {len(twins)} (gate: 53)")
for n in twins:
    if n in reach20:
        continue
    Y = T(T(6 * n))
    ts = time.time()
    r, pops = search(n, Y, 10 ** 7, 6, 4000)
    if r:
        c, d, path = r
        y = abs((1 - d) // 6)
        say(f"D2 level 2 n={n}: reached, cost {c}, landing pair ({6 * y - 1}, {6 * y + 1}), rows popped {pops}, "
            f"path {path} (composite: {[e for e in path if not isprime(abs(e))]}) ({time.time() - ts:.1f}s)")
    else:
        say(f"D2 level 2 n={n}: not reached within cost 6 and 4000 rows ({pops} popped, {time.time() - ts:.1f}s)")
say(f"(D2 done, {time.time() - t0:.1f}s)")

# ---------------- D7 the complete level-1 trees with no twin column above n ----------------
for n in [n for n in twins if n not in reach]:
    Y = T(6 * n)
    S, done = full_tree(Y, 300000)
    say(f"D7 n={n}: legs {Y - 1} = {factorint(Y - 1)}, {Y + 1} = {factorint(Y + 1)}; tree {len(S)} rows")
    for d in sorted(S, key=lambda e: -abs(e)):
        tw = " TWIN" if d != 1 and isprime(abs(d)) and isprime(abs(2 - d)) else ""
        say(f"    row {d} (column {(1 - d) // 6}): mirror slot {2 - d} = {factorint(abs(2 - d))}{tw}")


# ---------------- D6 full level-2 trees: do levels nest? ----------------
def full_tree_lim(Y, cap, limit, tcap):
    seen = {1 - Y, 1 + Y}
    stack = list(seen)
    partial = False
    ts = time.time()
    while stack:
        d = stack.pop()
        f = factors(2 - d, limit)
        if any(not isprime(p) for p in f):
            partial = True
        for e in [signed(q) for q in divisors_from(f)]:
            if e not in seen:
                seen.add(e)
                stack.append(e)
        if len(seen) > cap or time.time() - ts > tcap:
            return seen, partial, False
    return seen, partial, True


d6_m1 = []
d6_n = []
d6_sizes = []
d6_flags = []
for n in twins:
    Y1 = T(6 * n)
    Y2 = T(Y1)
    S, partial, done = full_tree_lim(Y2, 20000, 10 ** 7, 120)
    cols = {abs((1 - d) // 6) for d in S}
    d6_sizes.append(len(cols))
    if Y1 // 6 in cols:
        d6_m1.append(n)
    if n in cols:
        d6_n.append(n)
    if partial or not done:
        d6_flags.append((n, "partial" if partial else "", "capped" if not done else ""))
    tw_above = sorted({abs((1 - d) // 6) for d in S if d != 1 and abs((1 - d) // 6) > n
                       and isprime(abs(d)) and isprime(abs(2 - d))})
    say(f"D6 n={n}: level-2 tree {len(cols)} columns; twin columns above n: {len(tw_above)} "
        f"(largest {tw_above[-1] if tw_above else None}); contains m_1: {Y1 // 6 in cols}; contains n: {n in cols}"
        f"{'; partial' if partial else ''}{'; capped' if not done else ''}")
say(f"D6 level 2: tree contains m_1 at {len(d6_m1)} of {len(twins)}: {d6_m1}; contains n at {len(d6_n)}: {d6_n}")
say(f"D6 level 2: sizes min {min(d6_sizes)}, max {max(d6_sizes)}, median {sorted(d6_sizes)[len(d6_sizes) // 2]}; "
    f"flagged {d6_flags}")
say(f"(all done, {time.time() - t0:.1f}s)")

with open("session105_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
