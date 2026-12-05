"""Session 73: checks of statements at small q (no enumeration over growing machines).

Part 1 (q = 5..19): the pair walk of the two legs on [0, P].
  C1 k_L(P) = k_R(P) = prod(p - 1); C2 D(P - n) = D(n - 1); C3 aligned count = prod(p - 2) + 1;
  C4 steps at mirrored aligned columns; C5 n*, k_L(n*), k_R(n*) against the owner's A3 table; C6 n* < L2(q), q <= 31.
Part 2 (q = 29, 31): statement (ii) and statement (ii') of step 3.
"""
import math

def primes(n):
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]

PR = primes(100)

def L2(q):
    """exact: least L with P (1 - d)^L < 2 (Fractions; q <= 31 here)"""
    from fractions import Fraction
    rows = [p for p in PR if 5 <= p <= q]
    P = math.prod(rows)
    d = math.prod(Fraction(p - 2, p) for p in rows)
    L, v = 0, Fraction(P)
    while v >= 2:
        L += 1
        v *= (1 - d)
    return L

A3 = {5: (2, 1, 2), 7: (2, 1, 1), 11: (3, 1, 2), 13: (3, 1, 1), 17: (5, 2, 2), 19: (5, 2, 1), 23: (5, 1, 1),
      29: (7, 1, 3), 31: (7, 1, 2)}

print("Part 1")
for q in [5, 7, 11, 13, 17, 19]:
    rows = [p for p in PR if 5 <= p <= q]
    P = math.prod(rows)
    Lo = bytearray([1]) * (P + 1)
    Ro = bytearray([1]) * (P + 1)
    for p in rows:
        i6 = pow(6, -1, p)
        a, b = i6 % p, (-i6) % p          # left: 6n - 1 = 0 mod p; right: 6n + 1 = 0 mod p
        Lo[a::p] = bytearray(len(Lo[a::p]))
        Ro[b::p] = bytearray(len(Ro[b::p]))
    kL = [0] * (P + 1)
    kR = [0] * (P + 1)
    for n in range(1, P + 1):
        kL[n] = kL[n - 1] + Lo[n]
        kR[n] = kR[n - 1] + Ro[n]
    D = [kR[n] - kL[n] for n in range(P + 1)]
    c1 = (kL[P], kR[P], math.prod(p - 1 for p in rows))
    c2 = sum(1 for n in range(1, P + 1) if D[P - n] != D[n - 1])
    al = [n for n in range(P + 1) if Lo[n] and Ro[n]]
    c3 = (len(al), math.prod(p - 2 for p in rows) + 1)
    c4 = sum(1 for a in al if kL[P - a] != kL[P] - kR[a] or kR[P - a] != kR[P] - kL[a])
    ns = al[1]
    c5 = (ns, kL[ns], kR[ns]) == A3[q] and kL[ns] + kR[ns] <= ns + 1
    swap = sum(1 for n in range(P + 1) if Lo[n] != Ro[P - n])
    # the explicit inside column: n = t * P/5 with n = 2 mod 5
    Q = P // 5
    t = next(t for t in range(1, 5) if (t * Q) % 5 == 2)
    inside = t * Q
    Dmin, Dmax = min(D), max(D)
    zeros = sum(1 for n in range(1, P + 1) if D[n] == 0)
    print(f"q {q}: P {P}; C1 kL(P) {c1[0]} kR(P) {c1[1]} prod(p-1) {c1[2]}; C2 exceptions {c2}; "
          f"C3 aligned {c3[0]} vs {c3[1]}; C4 exceptions {c4}; C5 n* {ns} kL {kL[ns]} kR {kR[ns]} match {c5}; "
          f"swap exceptions {swap}; inside column {inside} aligned {bool(Lo[inside] and Ro[inside])}; "
          f"D range [{Dmin}, {Dmax}], D = 0 at {zeros} columns of [1, P]")

print("C6")
for q in [5, 7, 11, 13, 17, 19, 23, 29, 31]:
    print(f"  q {q}: n* {A3[q][0]}, L2 {L2(q)}, (q+1)^2/6 {(q + 1) ** 2 / 6:.1f}")

print("Part 2")
for q in [29, 31]:
    N = L2(q) - 1
    z = math.isqrt(N)
    small = [p for p in PR if 7 <= p <= z]
    big = [p for p in PR if z < p <= q]
    worst = None
    sum_rows = []
    for a in range(5):
        E = [x for x in range(1, N + 1) if (x + a) % 5 not in (1, 4)]
        phasings = [[]]
        for r in small:
            phasings = [ph + [u] for ph in phasings for u in range(r)]
        for ph in phasings:
            U = [x for x in E if all((x - u) % r not in (0, pow(3, -1, r)) for r, u in zip(small, ph))]
            tot = 0
            for p in big:
                h = pow(3, -1, p)
                cnt = [0] * p
                for x in U:
                    cnt[x % p] += 1
                hits = [cnt[v] + cnt[(v + h) % p] for v in range(p)]
                m = max(hits)
                tot += m
                bound = 2 * len(U) / p + 2
                ex = m - bound
                if worst is None or ex > worst[0]:
                    worst = (ex, a, tuple(ph), p, hits.index(m), m, len(U), bound)
            sum_rows.append((tot / len(U), tot, len(U), a, tuple(ph)))
    lo = min(sum_rows)
    hi = max(sum_rows)
    held = sum(1 for s in sum_rows if s[1] < s[2])
    fails = sorted((s[1] - s[2], s[3], s[4]) for s in sum_rows if s[1] >= s[2])
    print("  (ii') failing phasings (sum - |U|, a, phases):", fails)
    print(f"q {q}: N {N}, z {z}, small rows {small}, big rows {big}")
    print(f"  (ii) worst excess {worst[0]:.2f}: class a {worst[1]}, small phases {worst[2]}, row {worst[3]} "
          f"phase {worst[4]}, hits {worst[5]}, |U| {worst[6]}, bound {worst[7]:.2f}")
    print(f"  (ii') sum of row maxima / |U|: min {lo[0]:.3f} ({lo[1]}/{lo[2]}, a {lo[3]}, phases {lo[4]}), "
          f"max {hi[0]:.3f} ({hi[1]}/{hi[2]}, a {hi[3]}, phases {hi[4]}); phasings where (ii') holds: {held} of {len(sum_rows)}")
    # every exception to (ii) at this q
    exc = []
    for a in range(5):
        E = [x for x in range(1, N + 1) if (x + a) % 5 not in (1, 4)]
        phasings = [[]]
        for r in small:
            phasings = [ph + [u] for ph in phasings for u in range(r)]
        for ph in phasings:
            U = [x for x in E if all((x - u) % r not in (0, pow(3, -1, r)) for r, u in zip(small, ph))]
            for p in big:
                h = pow(3, -1, p)
                for v in range(p):
                    hv = sum(1 for x in U if x % p in (v, (v + h) % p))
                    if hv > 2 * len(U) / p + 2:
                        exc.append(p)
    from collections import Counter
    print(f"  (ii) exceptions (a, phasing, row, phase): {len(exc)}; by row {dict(Counter(exc))}")
