"""Session 127, part 3: the ray of a fixed column w across scales, and its covering sets.

Ray of w: members 6 * 3^j * w -+ 1, j = 0, 1, 2, ...
Gear p strikes the ray at scale j iff p | 6 * 3^j * w - 1 (left) or p | 6 * 3^j * w + 1 (right); the strike scales are
classes of j mod ord(3 mod p).
R1: the set S = {5, 7, 13, 73} (orders 4, 6, 3, 12; period 12): every class w mod 33215 whose ray S strikes at all
    twelve residues of j.
R2/R3: for w = 1..15, the least period L <= 360 at which the gears p < 10^6 with ord(3 mod p) | L cover Z/L; if none,
    the best coverage found.
R4: the blind-gear law against direct division, w <= 15, gears below 1000.
"""
import sys

from sympy import n_order, primerange

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


S = [5, 7, 13, 73]
P = 5 * 7 * 13 * 73
pr(f"# R1: S = {S}, orders {[n_order(3, p) for p in S]}, 3^12 - 1 = {3 ** 12 - 1} = 16 * {P}")
cov = []
for w in range(P):
    ok = True
    for j in range(12):
        M = 6 * pow(3, j, P) * w
        if not any((M - 1) % p == 0 or (M + 1) % p == 0 for p in S):
            ok = False
            break
    if ok:
        cov.append(w)
pr(f"# covered classes of w mod {P}: {len(cov)}; least {cov[:20]}")
if cov:
    w0 = cov[0]
    pr(f"# the ray of w0 = {w0}, scales 0..11: gear and member struck")
    for j in range(12):
        M = 6 * 3 ** j * w0
        hits = [f"{p}{'L' if (M - 1) % p == 0 else 'R'}" for p in S if (M - 1) % p == 0 or (M + 1) % p == 0]
        pr(f"j={j} | {M - 1}, {M + 1} | {' '.join(hits)}")

pr("# R2/R3: covering sets of the rays w = 1..15 (gears p < 10^6 with ord(3 mod p) | L, L <= 360)")
gears = [p for p in primerange(5, 10 ** 6)]
order = {p: n_order(3, p) for p in gears}
byord = {}
for p, o in order.items():
    byord.setdefault(o, []).append(p)


def classes(p, w, o):
    """strike scales of gear p on ray w, as residues mod o"""
    inv = pow(6 * w, -1, p) if (6 * w) % p else None
    if inv is None:
        return set()
    res = set()
    x = 1
    for j in range(o):
        if x == inv % p or x == (-inv) % p:
            res.add(j)
        x = x * 3 % p
    return res


for w in range(1, 16):
    found = None
    best = (0, 1, None)
    for L in range(1, 361):
        divs = [d for d in range(1, L + 1) if L % d == 0]
        covered = set()
        used = []
        for d in divs:
            for p in byord.get(d, []):
                c = classes(p, w, d)
                if not c:
                    continue
                new = {j for j in range(L) if j % d in c}
                if new - covered:
                    used.append(p)
                covered |= new
        if len(covered) / L > best[0] / best[1]:
            best = (len(covered), L, None)
        if len(covered) == L:
            found = (L, used)
            break
    if found:
        pr(f"w={w} | covered at L = {found[0]} | gears used {found[1]} | largest {max(found[1])}")
    else:
        pr(f"w={w} | no covering with L <= 360 | best coverage {best[0]}/{best[1]}")

pr("# R4: blind-gear law, w <= 15, gears 5 <= p < 1000")
bad = 0
for w in range(1, 16):
    for p in primerange(5, 1000):
        if (6 * w) % p == 0:
            continue
        o = order[p]
        inv = pow(6 * w, -1, p)
        sub = {pow(3, j, p) for j in range(o)}
        law = inv in sub or (p - inv) in sub
        direct = any((6 * pow(3, j, p) * w - 1) % p == 0 or (6 * pow(3, j, p) * w + 1) % p == 0 for j in range(o))
        bad += law != direct
pr(f"# R4 exceptions: {bad}")
out.close()
