"""Session 174, line S: checks for CAP and the goal tests of ideas 48-i and 48-ii.

Bounded and chunked: levels j = 1..6, columns w <= 1000 per level, gears <= 97. No full-period scan, no search.
Members are factored completely (sympy factorint, members below 9 * 10^6); no factorization is capped.
"""
from math import isqrt, log, gcd
from sympy import primerange, factorint, isprime, n_order

out = []


def P(*a):
    out.append(" ".join(str(x) for x in a))


def prod_gears(x):
    r = 1
    for p in primerange(5, x + 1):
        r *= p
    return r


# ---------------- Part A: CAP checks ----------------
P("== Part A: CAP checks ==")
P("P(17) =", prod_gears(17), " 17^4 =", 17 ** 4, " 18^4 =", 18 ** 4, " 19^4 =", 19 ** 4)
P("P(19) =", prod_gears(19), " 20^4 =", 20 ** 4, " 23^4 =", 23 ** 4)
P("P(23) =", prod_gears(23), " 24^4 =", 24 ** 4, " 38^4 =", 38 ** 4)
# The kernel route: base n = 19..37 from P(19) >= 23^4 and P(23) >= 38^4; step by halving with m + 1 >= 16.
base_bad = [n for n in range(19, 38) if (n + 1) ** 4 > (prod_gears(19) if n <= 22 else prod_gears(23))]
P("base n = 19..37, (n+1)^4 above the bound used:", len(base_bad), base_bad)
step_bad = [m for m in range(19, 2000) if 16 * (m + 1) ** 4 > (m + 1) ** 5]
P("step 16 (m+1)^4 <= (m+1)^5 at m = 19..1999, exceptions:", len(step_bad))
# The threshold: the bound fails at M exactly when P(floor sqrt M) < M^2 (K = P is then divisible by every gear).
fails = [M for M in range(25, 361) if prod_gears(isqrt(M)) < M * M]
holds = [M for M in range(25, 361) if prod_gears(isqrt(M)) >= M * M]
P("M in 25..360: bound fails at", len(fails), "values; holds at", holds)
P("M = 300: K = P(17) =", prod_gears(17), "< 300^2 =", 90000, ":", prod_gears(17) < 90000)
bad = []
for x in range(19, 1001):
    M = (x + 1) ** 2 - 1
    if prod_gears(x) < M * M:
        bad.append(x)
P("largest M per floor(sqrt M) = 19..1000 (M up to", (1001) ** 2 - 1, "): exceptions", len(bad))
# Instances. LIFT: K = 9^L - 1 against the member 6 * 3^L - 1.
P("LIFT instances (K = 9^L - 1, member M = 6 * 3^L - 1):")
P("| L | K < M^2 | M >= 361 | least gear p, p^2 <= M, p not dividing K |")
for L in (2, 6, 30):
    K = 9 ** L - 1
    M = 6 * 3 ** L - 1
    g = next((p for p in primerange(5, isqrt(M) + 1) if K % p), None)
    P(f"| {L} | {K < M * M} | {M >= 361} | {g} |")
P("HOME instances (K = M_z, product of gears 5..z; member M = 18 M_z + 1):")
P("| z | M | K < M^2 | least gear p, p^2 <= M, p not dividing K |")
for z in (5, 7, 11, 29):
    K = prod_gears(z)
    M = 18 * K + 1
    g = next((p for p in primerange(5, isqrt(M) + 1) if K % p), None)
    P(f"| {z} | {M} | {K < M * M} | {g} |")

# ---------------- Part B: goal tests on levels 1..6 ----------------
Q = 29
PQ = prod_gears(Q)
W = 1000


def real_strikers(n):
    f = factorint(n)
    return [p for p in f if p >= 5 and p * p <= n], f


P("")
P("== Part B1: idea 48-i(i), the classes of the closing gears of the carry ==")
P("Run from the origin: w = 1..w_j at j = 1..6 (w_j = 1, 2, 5, 20, 29, 32). Window: w = 1..%d per level." % W)
wj ={1: 1, 2: 2, 3: 5, 4: 20, 5: 29, 6: 32}
P("| j | N_j | phi(N_j) | teeth on the run (p, r, p mod N_j, r mod N_j, side) | teeth in w <= W | distinct classes of p | uniform expectation | p r = -+1 mod N_j exceptions |")
tot_teeth = 0
for j in range(1, 7):
    N = 6 * 3 ** j
    phi = 2 * 3 ** j
    run = []
    cls = set()
    n_teeth = 0
    exc = 0
    for w in range(1, W + 1):
        L, R = N * w - 1, N * w + 1
        if gcd(L * R, PQ) != 1:
            continue  # struck by a gear <= 29
        if isprime(L) and isprime(R):
            continue
        sL, fL = real_strikers(L)
        sR, fR = real_strikers(R)
        if len(sL) + len(sR) != 1:
            continue
        side, m, p = ("L", L, sL[0]) if sL else ("R", R, sR[0])
        r = m // p
        n_teeth += 1
        cls.add(p % N)
        want = (-1 if side == "L" else 1) % N
        if (p * r) % N != want:
            exc += 1
        if w <= wj[j]:
            run.append((p, r, p % N, r % N, side, w))
    tot_teeth += n_teeth
    exp = phi * (1 - (1 - 1 / phi) ** n_teeth)
    P(f"| {j} | {N} | {phi} | {run} | {n_teeth} | {len(cls)} | {exp:.1f} | {exc} |")

P("")
P("== Part B2: idea 48-i(ii), the tooth side's mass at a free range (q = 29 fixed, members above q^2) ==")
P("Mass at member X: sum of 2/p over gears 29 < p <= sqrt(X) (the expected number of carry strikes on a 29-open column).")
P("| j | members up to | sqrt | carry mass | 29-open columns | twin | not twin | share not twin | 1 - prod(1 - 2/p) |")
for j in range(1, 7):
    N = 6 * 3 ** j
    X = N * W + 1
    s = isqrt(X)
    gears = list(primerange(Q + 1, s + 1))
    mass = sum(2 / p for p in gears)
    pr = 1.0
    for p in gears:
        pr *= 1 - 2 / p
    op = tw = 0
    for w in range(1, W + 1):
        L, R = N * w - 1, N * w + 1
        if gcd(L * R, PQ) != 1:
            continue
        op += 1
        if isprime(L) and isprime(R):
            tw += 1
    P(f"| {j} | {X} | {s} | {mass:.3f} | {op} | {tw} | {op - tw} | {(op - tw) / op:.3f} | {1 - pr:.3f} |")
P("Mass at fixed q = 29 as the member grows (written, Mertens: 2 ln(ln sqrt X / ln q) + O(1/ln q)):")
P("| log10 X | carry mass (sum 2/p, 29 < p <= sqrt X) | 2 ln(ln sqrt X / ln 29) |")
for e in (4, 6, 8, 10, 12):
    s = isqrt(10 ** e)
    mass = sum(2 / p for p in primerange(Q + 1, s + 1))
    P(f"| {e} | {mass:.3f} | {2 * log(log(s) / log(Q)):.3f} |")
P("Band's fixed range (members up to q^3): mass sum 2/p over q < p <= q^1.5:")
P("| q | mass | 2 ln 1.5 |")
for q in (29, 97, 997, 9973):
    s = int(q ** 1.5)
    mass = sum(2 / p for p in primerange(q + 1, s + 1))
    P(f"| {q} | {mass:.3f} | {2 * log(1.5):.3f} |")

P("")
P("== Part B3: idea 48-ii(i), the carry above a lift ==")
P("K95 meets_pm read on one lift orbit: gear p strikes 3^k y for some k exactly when +-(6y)^-1 mod p lies in <3> mod p.")
P("Residues mod p only, one period ord_p(3) per gear, y = the twin columns t_1, t_2, t_3 = 3, 18, 135; gears 5..97.")
P("| y | gears that strike the orbit (law) | gears that strike (residue check) | exceptions | forced gears among them |")
gears = list(primerange(5, 98))
forced = []
for p in gears:
    o = n_order(3, p)
    sub = {pow(3, k, p) for k in range(o)}
    if len(sub | {(-x) % p for x in sub}) == p - 1:
        forced.append(p)
for y in (3, 18, 135):
    law, chk = [], []
    for p in gears:
        if (6 * y) % p == 0:
            continue
        o = n_order(3, p)
        sub = {pow(3, k, p) for k in range(o)}
        inv = pow(6 * y, -1, p)
        if inv in sub or (-inv) % p in sub:
            law.append(p)
        if any((6 * pow(3, k, p) * y - 1) % p == 0 or (6 * pow(3, k, p) * y + 1) % p == 0 for k in range(o)):
            chk.append(p)
    P(f"| {y} | {len(law)} | {len(chk)} | {len(set(law) ^ set(chk))} | {len([p for p in law if p in forced])} |")
P("Forced gears (<3> together with -<3> is all of (Z/p)*; they strike every lift orbit once per period), 5..97:")
P(forced, " count", len(forced), "of", len(gears))
P("Integer check on levels 1..6: y = t_1 = 3 lifted to 3^k * 3, k = 0..5 (levels 1..6):")
P("| k | level | members | twin | real strikers |")
for k in range(6):
    yy = 3 ** k * 3
    L, R = 6 * yy - 1, 6 * yy + 1
    sL, _ = real_strikers(L)
    sR, _ = real_strikers(R)
    P(f"| {k} | {k + 1} | {L}, {R} | {isprime(L) and isprime(R)} | {sorted(set(sL + sR))} |")

P("")
P("== Part B4: idea 48-ii(ii), the lift composed with a home image ==")
P("Column w = M_z at level j + k; controlled set: the gears of K = M_z (9^k - 1); member 6 * 3^(j+k) M_z - 1.")
P("Levels j + k <= 6 with j >= 1, k >= 1; z = 5, 7.")
P("| z | j | k | member | K < member^2 | M_z 3^k <= member | least uncontrolled gear p, p^2 <= member | member twin-side prime |")
for z in (5, 7):
    Mz = prod_gears(z)
    for j in range(1, 6):
        for k in range(1, 7 - j):
            mem = 6 * 3 ** (j + k) * Mz - 1
            K = Mz * (9 ** k - 1)
            g = next((p for p in primerange(5, isqrt(mem) + 1) if K % p), None)
            P(f"| {z} | {j} | {k} | {mem} | {K < mem * mem} | {Mz * 3 ** k <= mem} | {g} | {isprime(mem)} |")

open("C:/dev/clean/work/S/session174a_out.txt", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
