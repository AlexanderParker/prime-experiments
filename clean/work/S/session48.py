"""Session 48, line S at LC.

B: the owner's stored record certificates at q = 43..67, decomposed by the top row (big integers).
C: the step inequality F(M + p') <= F(M) + p' off the ladder, 249 steps.
T: slide the comb. E_M(a, n) = the longest stretch of machine M (between two of its openings) whose interior
   openings all lie on a comb {x, x + a} + nZ; F(M + p') = E_M(2m, p') for a prime p' = 6m -+ 1 not in M (JL).
Column c is struck by row p iff p | 6c - 1 or p | 6c + 1, i.e. c = +-6^(-1) mod p. F = largest gap between
consecutive openings (J = F - 1 is the longest struck run).
"""
import itertools
import math

import numpy as np

PR = [5, 7, 11, 13, 17, 19, 23]
ALL = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67]


def u(p):
    return pow(6, -1, p)


def gaps_of(rows):
    P = math.prod(rows)
    struck = np.zeros(P, dtype=bool)
    for p in rows:
        struck[u(p)::p] = True
        struck[p - u(p)::p] = True
    o = np.flatnonzero(~struck).astype(np.int64)
    return P, np.diff(o, append=o[0] + P)


def comb(d, P, n, full=False):
    """All tooth distances a = 1..n//2 at once, on the cyclic gap sequence d of one period P.
    E0: longest chain whose interior openings lie in one class mod n (pads only); it serves every a.
    G[a]: longest chain whose interior openings lie in two classes at distance a (0 if there is none).
    A chain = consecutive gaps d[A..B]; interior gaps are 0, +a, -a mod n with the nonzero ones alternating."""
    N = len(d)
    pre = np.concatenate(([0], np.cumsum(d)))
    e = d % n
    nz = np.flatnonzero(e)
    K = len(nz)
    h = n // 2
    G = np.zeros(h + 1, dtype=np.int64)
    KL = np.zeros(h + 1, dtype=np.int64)
    if K == 0:
        return None
    f = e[nz]

    def pos(j):
        return nz[j % K] + N * (j // K)

    def pe(x):
        return pre[x % N] + P * (x // N)

    k = np.arange(K)
    A0, B0 = pos(k), pos(k + 1)
    tot0, kil0 = pe(B0 + 1) - pe(A0), B0 - A0
    E0, K0 = int(tot0.max()), int(kil0.max())
    b = (f + np.roll(f, -1)) % n == 0
    br = np.flatnonzero(~b)
    unb, runs = set(), None
    if len(br) == 0:
        unb.add(int(min(f[0], n - f[0])))
    else:
        start = (br + 1) % K
        end = np.roll(br, -1)
        L = (end - start) % K + 1
        A, B = pos(br), pos(br + L + 1)
        tot, kil = pe(B + 1) - pe(A), B - A
        cls = np.minimum(f[start], n - f[start])
        np.maximum.at(G, cls, tot)
        np.maximum.at(KL, cls, kil)
        if full:
            runs = (cls, tot, kil, tot0, kil0)
    return E0, G, KL, K0, unb, runs


def strikers(c, rows):
    out = []
    for p in rows:
        r = c % p
        if r == u(p):
            out.append(p)
        elif r == p - u(p):
            out.append(p)
    return out


def part_b():
    print("B: the stored record certificates, decomposed by the top row")
    cert = {43: (102, 2042071875419561), 47: (117, 54902277074690098), 53: (144, 1249461754311661376),
            59: (160, 247344541058571239023), 61: (179, 13169725611018917022346),
            67: (213, 57893748420785405877249)}
    owner = {43: ([62, 13, 25], 14, 87), 47: ([84, 30, 1], 31, 85), 53: ([21, 17, 34, 69], 53, 90),
             59: ([32, 117, 9], 118, 41), 61: ([14, 101, 62], 102, 76), 67: ([96, 44, 66, 4], 112, 100)}
    ndiff = 0
    for q, (J, s0) in cert.items():
        rows = [p for p in ALL if p <= q]
        m = (q + 1) // 6
        ok_at = None
        for s in (s0, s0 + 1, s0 - 1):
            if (not strikers(s - 1, rows) and not strikers(s + J, rows)
                    and all(strikers(c, rows) for c in range(s, s + J))):
                ok_at = s
                break
        if ok_at is None:
            print(f"  q = {q}: the start {s0} is NOT a struck run of {J} columns between two openings")
            ndiff += 1
            continue
        s = ok_at
        st = [strikers(c, rows) for c in range(s, s + J)]
        kills = [i for i, x in enumerate(st) if x == [q]]
        edges = [-1] + kills + [J]
        old = [edges[i + 1] - edges[i] - 1 for i in range(len(edges) - 1)]
        inner = []
        for i in range(len(kills) - 1):
            D = kills[i + 1] - kills[i]
            laps, r = divmod(D, q)
            arc = {0: "pad", 2 * m: "short arc", q - 2 * m: "long arc"}.get(r, f"off the arcs ({r})")
            inner.append(f"{D} = {laps} x {q} + {arc}" if laps else f"{D} = {arc}")
        span = kills[-1] - kills[0]
        ends = old[0] + old[-1]
        five = sum(1 for x in st if 5 in x)
        nosole = [p for p in rows if not any(x == [p] for x in st)]
        one = sum(1 for x in st if len(x) == 1)
        same = (old, span, ends) == owner[q]
        ndiff += not same
        print(f"  q = {q} (m = {m}, arcs {2 * m} / {q - 2 * m}): start {s}"
              f"{'' if s == s0 else ' (owner start ' + str(s0) + ' is the opening before)'}; J = {J}; "
              f"kills {len(kills)} at offsets {kills}; old runs {old}; inner: {'; '.join(inner)}; "
              f"first to last kill {span}; end runs {ends}; row 5 strikes {five} "
              f"(max {J - (3 * J) // 5}); rows nowhere the only striker: {nosole}; one-striker columns {one}; "
              f"owner's row {'reproduced' if same else 'DIFFERS: ' + str(owner[q])}")
    print(f"  differences from the owner's table: {ndiff}")


def part_c():
    print("C: the step inequality F(M + p') <= F(M) + p' off the ladder")
    base = PR[:6]
    cache, Fof = {}, {}

    def get(rows):
        key = tuple(sorted(rows))
        if key not in Fof:
            P, d = gaps_of(key)
            Fof[key] = int(d.max())
            if 23 not in key:
                cache[key] = (P, d)
        return Fof[key]

    steps = []
    for r in range(1, 7):
        for M in itertools.combinations(base, r):
            for pn in PR:
                if pn in M:
                    continue
                F = get(M)
                Fn = get(M + (pn,))
                P, d = cache[tuple(M)]
                m = (pn + 1) // 6
                a = min(2 * m, pn - 2 * m)
                E0, G, KL, K0, unb, runs = comb(d, P, pn, full=True)
                E = max(E0, int(G[a]))
                krec = 0
                if runs is not None:
                    cls, tot, kil, tot0, kil0 = runs
                    sel = (cls == a) & (tot == E)
                    if sel.any():
                        krec = int(kil[sel].max())
                    if E0 == E:
                        krec = max(krec, int(kil0[tot0 == E].max()))
                kany = max(int(KL[a]), K0)
                steps.append(dict(M=M, p=pn, F=F, Fn=Fn, E=E, top=pn > max(M), krec=krec, kany=kany))
    gate = sum(1 for s in steps if s["E"] != s["Fn"])
    viol = [s for s in steps if s["Fn"] > s["F"] + s["p"]]
    top = [s for s in steps if s["top"]]
    print(f"  steps {len(steps)}; comb routine against the direct sieve of M + p': {gate} differences")
    print(f"  new row above every row of M: {len(top)} steps, violations "
          f"{sum(1 for s in top if s['Fn'] > s['F'] + s['p'])}, closest F' - F - p' = "
          f"{max(s['Fn'] - s['F'] - s['p'] for s in top)}, most kills in a record chain "
          f"{max(s['krec'] for s in top)}, in any chain {max(s['kany'] for s in top)}")
    byrow = {}
    for s in viol:
        byrow[s["p"]] = byrow.get(s["p"], 0) + 1
    print(f"  violations {len(viol)}, by new row {byrow}; most kills in a record chain of a violator "
          f"{max(s['krec'] for s in viol)}, in any chain of a violator {max(s['kany'] for s in viol)}")
    for s in sorted(viol, key=lambda s: -(s["Fn"] - s["F"] - s["p"]))[:4]:
        print(f"    {s['M']} + {s['p']}: F {s['F']} -> {s['Fn']} (excess {s['Fn'] - s['F'] - s['p']}, "
              f"kills in the record chain {s['krec']})")
    big = [s for s in steps if s["p"] >= 11]
    print(f"  new row 11 or larger: {len(big)} steps, violations "
          f"{sum(1 for s in big if s['Fn'] > s['F'] + s['p'])}, most kills in a record chain "
          f"{max(s['krec'] for s in big)}, in any chain {max(s['kany'] for s in big)}")
    for pn in (5, 7):
        ss = [s for s in steps if s["p"] == pn]
        print(f"  new row {pn}: {len(ss)} steps, violations {sum(1 for s in ss if s['Fn'] > s['F'] + s['p'])}, "
              f"most kills in a record chain {max(s['krec'] for s in ss)}, in any chain {max(s['kany'] for s in ss)}")
    return cache


def part_t(cache):
    print("T: slide the comb. E_q(a, n) for the ladder machines q = 5..23, laps n = 2..29, every tooth distance a")
    NEXT = {5: 7, 7: 11, 11: 13, 13: 17, 17: 19, 19: 23, 23: 29}
    for M, a, n, want in (((7, 11, 17, 19), 2, 5, 21), ((7, 11, 13, 17, 19), 2, 5, 25)):
        P, d = cache[M]
        E0, G, KL, K0, unb, _ = comb(d, P, n)
        print(f"  gate {M} + comb(a = {a}, n = {n}): E = {max(E0, int(G[a]))} (owner: {want})")
    tot_combs = tot_el = tot_w = 0
    closest = (-10 ** 9, None)
    el_list, w_list, below = [], [], {}
    for q in PR:
        rows = tuple(p for p in PR if p <= q)
        if rows in cache:
            P, d = cache[rows]
        else:
            P, d = gaps_of(rows)
        F = int(d.max())
        F2 = int((d + np.roll(d, 1)).max())
        line_lo, line_hi = [], []
        for n in range(2, 30):
            res = comb(d, P, n)
            E0, G, KL, K0, unb, _ = res
            Es = {}
            for a in range(1, n // 2 + 1):
                Es[a] = math.inf if a in unb else max(E0, int(G[a]))
            best = max(Es.values())
            abest = [a for a in Es if Es[a] == best]
            W = (n * n - n) // 6
            if n > q:
                for a, E in Es.items():
                    tot_combs += 1
                    if E > F + n:
                        tot_el += 1
                        el_list.append((q, n, a, E, F + n))
                    if E > W:
                        tot_w += 1
                        w_list.append((q, n, a, E, W))
                    if E - F - n > closest[0]:
                        closest = (E - F - n, (q, n, a, E))
                line_hi.append(f"{n}: {best} (a = {abest}; E - F - n = {best - F - n}; W(n) = {W})")
                if n == NEXT[q]:
                    m = (n + 1) // 6
                    a = min(2 * m, n - 2 * m)
                    print(f"  gate q = {q}, n = q' = {n}, a = {a}: E = {Es[a]} (F(q') = "
                          f"{dict(zip(PR[1:] + [29], [5, 7, 11, 18, 25, 34, 43]))[n]}); "
                          f"max over a: {best} at a = {abest}")
            else:
                ex = "unbounded" if best == math.inf else str(best - F - n)
                nv = sum(1 for E in Es.values() if E > F + n)
                line_lo.append(f"{n}: {ex} [{nv} of {len(Es)} a]")
                below.setdefault(q, []).append((n, nv, len(Es)))
        print(f"  q = {q}: F = {F}, F_2 = {F2}")
        print(f"    laps n <= q, max over a of E - F - n [tooth distances breaking E <= F + n]: " + "; ".join(line_lo))
        print(f"    laps n > q, max over a of E: " + "; ".join(line_hi), flush=True)
    print(f"  combs with q < n <= 29: {tot_combs}; E > F(q) + n at {tot_el}: {el_list[:12]}")
    print(f"  closest E - F - n among them: {closest}")
    print(f"  E > floor((n^2 - n)/6) at {tot_w}: {w_list[:20]}")
    for q, lst in below.items():
        hold = [n for n, nv, na in lst if nv == 0]
        print(f"  q = {q}: laps n <= q with no tooth distance breaking E <= F + n: {hold}")


part_b()
cache = part_c()
part_t(cache)
