"""Session 106 checks: the layer law. Where do the twin columns above n sit in the one tree, and which of them have a
construction-fixed step row (a leg)?
Part A (levels 1, 2): 0-1 BFS from the two leg rows (mirror step cost 0, proper step cost 1 = depth). For every twin
column above n held, its step row (the parent of the member reached by a proper step), the step row's depth, whether
it is a leg, whether its value is another construction value (an earlier leg, a base-pair row), its signed residue
mod 2*3^(k+1), and whether a gate is a step of it.
Part B (every level): twin pairs (p, p+2), p+2 <= 10^6; a member q is a row of level k >= 1 iff T^k(6n) = +-1 mod q
(K58); only q with 3^(k+1) | q -+ 1 can be (K59), so k <= v_3(q -+ 1) - 1."""
import time
from collections import deque
from sympy import factorint, isprime, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def signed(q):
    return q if q % 6 == 1 else -q


def divisors_from(f):
    ds = [1]
    for p, e in f.items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return [d for d in ds if d > 1]


FAC = {}


def factors(m, limit):
    m = abs(m)
    if (m, limit) not in FAC:
        FAC[(m, limit)] = factorint(m, limit=limit) if limit else factorint(m)
    return FAC[(m, limit)]


def explore(Y, limit, cap, tcap):
    legs = (1 - Y, 1 + Y)
    dist = {legs[0]: 0, legs[1]: 0}
    par = {legs[0]: None, legs[1]: None}
    dq = deque(legs)
    ts = time.time()
    done = True
    while dq:
        d = dq.popleft()
        e = 2 - d
        if dist.get(e, 1 << 30) > dist[d]:
            dist[e] = dist[d]
            par[e] = ("mirror", d)
            dq.appendleft(e)
        for q in divisors_from(factors(e, limit)):
            if q == abs(e):
                continue
            f = signed(q)
            if dist.get(f, 1 << 30) > dist[d] + 1:
                dist[f] = dist[d] + 1
                par[f] = ("step", d)
                dq.append(f)
        if len(dist) > cap or time.time() - ts > tcap:
            done = False
            break
    return dist, par, done


twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(twins)}")
t0 = time.time()

# ---------------- Part A ----------------
for K in (1, 2):
    mod = 2 * 3 ** (K + 1)
    bases_leg = []
    tot = leg_tot = cons = 0
    depth_hist = {}
    res_lo = [0, 0]
    res_hi = [0, 0]
    base_rate = [0, 0]
    y3_exc = 0
    gate_arrow = 0
    capped = 0
    leg_examples = []
    for n in twins:
        Ys = [6 * n]
        for _ in range(K):
            Ys.append(T(Ys[-1]))
        Y = Ys[K]
        lim = 0 if K == 1 else 10 ** 7
        dist, par, done = explore(Y, lim, 20000, 30)
        capped += not done
        legs = {1 - Y, 1 + Y}
        consvals = {1 - 6 * n, 1 + 6 * n}
        gates = set()
        for j in range(K):
            consvals |= {1 - Ys[j], 1 + Ys[j]}
            for v in (Ys[j] - 1, Ys[j] + 1):
                gates |= {p for p in factors(v, 0 if j < 2 else lim) if p >= 5}
        for d, dd in dist.items():
            if dd >= 2:
                base_rate[0] += 1
                base_rate[1] += (d % mod == 1)
        seen_cols = set()
        has_leg = False
        for d in list(dist):
            if d == 1 or not (isprime(abs(d)) and isprime(abs(2 - d))):
                continue
            y = abs((1 - d) // 6)
            if y <= n or y in seen_cols:
                continue
            seen_cols.add(y)
            # the member reached by a proper step (or a leg)
            r = d if (par[d] is None or par[d][0] == "step") else 2 - d
            if r not in par:
                r = d
            if par[r] is None:
                P = r  # the top pair itself: its step row is the other leg via the mirror
                Pdepth = 0
                isleg = True
            else:
                P = par[r][1]
                Pdepth = dist[P]
                isleg = P in legs
            tot += 1
            depth_hist[Pdepth] = depth_hist.get(Pdepth, 0) + 1
            if isleg:
                leg_tot += 1
                has_leg = True
                if y % 3 ** K != 0:
                    y3_exc += 1
                if len(leg_examples) < 12:
                    leg_examples.append((n, (6 * y - 1, 6 * y + 1)))
            elif P in consvals:
                cons += 1
            if Pdepth <= 1:
                res_lo[0] += 1
                res_lo[1] += (P % mod == 1)
            else:
                res_hi[0] += 1
                res_hi[1] += (P % mod == 1)
            if any((P - 2) % g == 0 for g in gates):
                gate_arrow += 1
        if has_leg:
            bases_leg.append(n)
    say(f"A level {K}: above-R twin columns held: {tot}; with a leg as step row: {leg_tot} "
        f"({100 * leg_tot / max(tot, 1):.1f}%) at {len(bases_leg)} bases: {bases_leg}")
    say(f"A level {K}: examples (n, pair) with a leg as step row: {leg_examples}")
    say(f"A level {K}: step rows (not legs) equal to a construction value: {cons} of {tot - leg_tot}")
    say(f"A level {K}: depth of the step row: {dict(sorted(depth_hist.items()))}; "
        f"median {sorted(k for k, v in depth_hist.items() for _ in range(v))[tot // 2] if tot else None}")
    say(f"A level {K}: step rows at depth <= 1 with signed residue 1 mod {mod}: {res_lo[1]} of {res_lo[0]}; "
        f"depth >= 2: {res_hi[1]} of {res_hi[0]} ({100 * res_hi[1] / max(res_hi[0], 1):.1f}%); all tree rows at "
        f"depth >= 2: {100 * base_rate[1] / max(base_rate[0], 1):.1f}%")
    say(f"A level {K}: leg-step twin columns with 3^{K} not dividing y: {y3_exc}")
    say(f"A level {K}: step rows with a gate among their steps: {gate_arrow} of {tot}")
    say(f"A level {K}: trees stopped at the cap (20000 rows or 30 s): {capped} ({time.time() - t0:.1f}s)")

# ---------------- Part B ----------------
LIM = 10 ** 6
P = list(primerange(5, LIM + 3))
Pset = set(P)
pairs = [(p, p + 2) for p in P if p + 2 in Pset]
say(f"B: twin pairs with p + 2 <= {LIM}: {len(pairs)}")


def v3(x):
    v = 0
    while x % 3 == 0:
        x //= 3
        v += 1
    return v


members = []
for p, p2 in pairs:
    for q in (p, p2):
        kmax = max(v3(q - 1), v3(q + 1)) - 1
        if kmax >= 1:
            members.append((q, kmax, (p, p2)))
say(f"B: twin members with 9 | q -+ 1 (possible rows of some level >= 1): {len(members)}")

rows_by_n = {}
for n in twins:
    found = []
    for q, kmax, pr in members:
        y = (6 * n) % q
        for k in range(1, kmax + 1):
            y = (y * y * y - 3 * y) % q
            if y == 1 or y == q - 1:
                found.append((k, q, "N" if y == 1 else "N'", pr))
                break
    rows_by_n[n] = found

# B1 validation against the factorizations of the level-1 and level-2 legs
mism = 0
for n in twins:
    Y1 = T(6 * n)
    Y2 = T(Y1)
    for K, Y in ((1, Y1), (2, Y2)):
        fac_set = {(q, "N") for q in factorint(Y - 1) if q <= LIM + 2} | {(q, "N'") for q in factorint(Y + 1) if q <= LIM + 2}
        tw = {(q, s) for (q, s) in fac_set if (q - 2 in Pset or q + 2 in Pset) and q in Pset}
        tw = {(q, s) for (q, s) in tw if max(v3(q - 1), v3(q + 1)) - 1 >= 1}
        got = {(q, s) for (k, q, s, pr) in rows_by_n[n] if k == K}
        if tw != got:
            mism += 1
            say(f"B1 mismatch n={n} level {K}: factorization {sorted(tw)}, iteration {sorted(got)}")
say(f"B1: base-levels (levels 1, 2) where the iteration and the factorizations disagree: {mism}")

b2 = []
b3 = []
b4 = []
for n in twins:
    R = 6 * n + 2
    k0 = 0
    while 3 ** (k0 + 1) < 6 * n + 4:
        k0 += 1
    above = [f for f in rows_by_n[n] if f[3][0] > R]
    if above:
        b2.append(n)
        least = min(f[0] for f in above)
        b4.append((n, least, k0, least >= k0))
    lv = {}
    for k, q, s, pr in rows_by_n[n]:
        lv.setdefault((k, pr), []).append((q, s))
    dbl = [(k, pr, v) for (k, pr), v in lv.items() if len(v) == 2 and pr[0] > R]
    if dbl:
        b3.append((n, dbl))
    say(f"B n={n}: twin-member rows (level, q, leg, pair): {rows_by_n[n][:8]}{' ...' if len(rows_by_n[n]) > 8 else ''} "
        f"({len(rows_by_n[n])}; above R {len(above)}; k0 = {k0})")
say(f"B2: bases with a twin member above R that is a row of some level >= 1: {len(b2)} of {len(twins)}; "
    f"without: {[n for n in twins if n not in b2]}")
say(f"B3: double teeth above R (both members rows of one level): {len(b3)}: {b3}")
say(f"B4: (n, least level with an above-R twin-member row, k0, least >= k0): {b4}")
say(f"B4: bases whose least level is at or beyond k0: {sum(1 for x in b4 if x[3])} of {len(b4)}")
lvl_hist = {}
for n in twins:
    for k, q, s, pr in rows_by_n[n]:
        lvl_hist[k] = lvl_hist.get(k, 0) + 1
say(f"B: twin-member rows by level (all bases): {dict(sorted(lvl_hist.items()))}")
say(f"(all done, {time.time() - t0:.1f}s)")

with open("session106_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
