"""Session 92 checks: H-trees above L, stuck rows, their turn columns, the level-row laws M1..M4."""
from sympy import factorint, isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def star(p):
    return p if p % 6 == 1 else -p


def kcol(p):
    return -(star(p) - 1) // 6


AR = {}


def arrows(r):
    if r not in AR:
        AR[r] = sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)
    return AR[r]


def twin_above(r, L):
    return (r % 6 == 5 and isprime(r + 2) and r > L) or (r % 6 == 1 and isprime(r - 2) and r - 2 > L)


def stuck(r, L):
    return r > L and not twin_above(r, L) and all(q <= L for q in arrows(r))


def htree(p, L):
    """Rows H-reachable from p (p > L), and whether a twin pair above L is among them."""
    seen, stack = {p}, [p]
    while stack:
        x = stack.pop()
        for q in arrows(x):
            if q > L and q not in seen:
                seen.add(q)
                stack.append(q)
    return seen


def analyse(n, levels):
    X = 6 * n
    L = X - 1
    x = X
    res = []
    for k in range(1, levels + 1):
        x = T(x)
        for v in (x - 1, x + 1):
            for p in factorint(v):
                if p > L:
                    res.append((k, p, htree(p, L)))
    return L, res


# K1..K4 and S1 on the 314 bases at level 1
twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
exc = 0
nb = 0
stuck_seen = 0
for n in twins:
    L, res = analyse(n, 1)
    R = L + 2
    climbs = any(any(twin_above(s, L) for s in tr) for _, _, tr in res)
    stopped_all = all(all(any(stuck(z, L) for z in htree(s, L)) for s in tr) for _, _, tr in res)
    if climbs == stopped_all and res:
        exc += 1
    if not res and climbs:
        exc += 1
    if not climbs:
        nb += 1
        for _, _, tr in res:
            for s in tr:
                # a row of the tree with no arrow in H is stuck (K3's descent)
                if not any(q > L for q in arrows(s)) and not stuck(s, L) and not twin_above(s, L):
                    exc += 1
                stuck_seen += stuck(s, L)
    if R in set().union(*[tr for _, _, tr in res]) if res else False:
        if not stuck(R, L):
            exc += 1
say(f"K3/S1: bases {len(twins)}, not climbing {nb}, stuck rows met there {stuck_seen}, exceptions {exc}")

# K1 on all walks: every row on a walk ending above R is above R (checked along every arrow from rows < 200000)
exc = 0
for r in range(5, 20000):
    if isprime(r):
        for q in arrows(r):
            for L in range(5, 300, 6):
                if q > L + 2 and not r > L + 2:
                    exc += 1
say(f"K1 one-step invariant (rows < 20000, L = 5 mod 6 below 300): exceptions {exc}")

# S2 and Part 2
for n, lv in ((2, 1), (23, 2), (87, 2)):
    L, res = analyse(n, lv)
    st = sorted({s for _, _, tr in res for s in tr if stuck(s, L)})
    cl = sorted({s for _, _, tr in res for s in tr if twin_above(s, L)})
    say(f"column {n}, L = {L}, levels <= {lv}: stuck rows {st}; twin members above L in the trees {cl}")
    for k, p, tr in res:
        say(f"   level {k} row {p if p < 10**9 else str(len(str(p))) + '-digit'}: tree above L {sorted(x if x < 10**9 else -len(str(x)) for x in tr)}")


def turn_report(r, L):
    kr = kcol(r)
    m = 2 - star(r)
    lines = [f"row {r} (L = {L}): own column {kr}, turn column {-kr} holds {6 * (-kr) - 1} = {dict(factorint(abs(6 * (-kr) - 1)))}; "
             f"2 - r* = {m}; stuck {stuck(r, L)}"]
    for q in arrows(r):
        w = m // star(q)
        kw = -(w - 1) // 6
        ok = (-kr == kcol(q) + star(q) * kw) and ((-kr) % q == pow(6, -1, q))
        lines.append(f"     arrow {q}: a_q = {pow(6, -1, q)}, -k_r mod q = {(-kr) % q}, tooth k_w = {kw} (w = {w}), "
                     f"-k_r = k_q + q* k_w: {ok}, offset of k_q from home {kcol(q)}")
    return "\n".join(lines)


for r, L in ((1459, 137), (257, 137), (18379, 521)):
    say(turn_report(r, L))

# M1, M2 on levels 1, 2 for bases to column 60; M3 on level 1 for the 314 bases; M4 instance
exc1 = exc2 = exc3 = 0
for n in twins:
    X = 6 * n
    L = X - 1
    for k, lv in ((1, T(X)),) + (((2, T(T(X))),) if n <= 60 else ()):
        for v in (lv - 1, lv + 1):
            f = factorint(v)
            for p in f:
                if p < 2 * 3 ** (k + 1) - 1:
                    exc1 += 1
            if len(f) == 1 and list(f.values())[0] == 1:
                partner = lv + 1 if v == lv - 1 else lv - 1
                if arrows(v) != sorted(factorint(partner)):
                    exc2 += 1
    if True:
        N, Np = T(X) - 1, T(X) + 1
        for p in factorint(N):
            c = -N // star(p)
            t = (1 - c) // 6
            q = (star(p) - 2)
            assert q * c == 12 * t - Np
            for r in [r for r in range(5, 400) if isprime(r) and c % r]:
                if ((q % r) == 0) != ((12 * t - Np) % r == 0):
                    exc3 += 1
        for s in factorint(Np):
            c = Np // star(s)
            t = (1 - c) // 6
            q = (star(s) - 2)
            assert q * c == 12 * t + N
            for r in [r for r in range(5, 400) if isprime(r) and c % r]:
                if ((q % r) == 0) != ((12 * t + N) % r == 0):
                    exc3 += 1
say(f"M1 level rows >= 2*3^(k+1) - 1: exceptions {exc1}; M2 prime level number's arrows = partner's rows: exceptions {exc2}; "
    f"M3 extended step-one law (rows < 400): exceptions {exc3}")
say(f"M4: 1459 stuck {stuck(1459, 137)}, p* mod 18 = {star(1459) % 18}, arrows {arrows(1459)} (mod 18: {[q % 18 for q in arrows(1459)]}); "
    f"1801 stuck {stuck(1801, 137)}, p* mod 18 = {star(1801) % 18}, arrows {arrows(1801)}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session92_out.txt", "w"))
