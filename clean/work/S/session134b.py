"""Session 134, Part 2: the ray, its gears, periods and first appearances.

Table A: rays w = 1, 5, 7, 11, 35, 385, 401 and w_6 (least w met by no gear of period <= 6), positions j = 0..12,
both members factored completely. Table B: gears 5 <= q < 100. Checks C1-C8 of session134.md section 2.3.
Run: uv run --no-project --with sympy python session134b.py
"""
from math import gcd

from sympy import factorint, isprime, n_order, primerange

out = []


def P(*a):
    out.append(" ".join(str(x) for x in a))


def v3(n):
    c = 0
    while n % 3 == 0:
        n //= 3
        c += 1
    return c


_per = {}


def period(q):
    if q not in _per:
        _per[q] = n_order(9, q)
    return _per[q]


def depth(q):
    return v3(q * q - 1) - 1


def side(q):
    return "+" if (q - 1) % 3 == 0 else "-"


def meets_rule(q, w):
    return pow(6 * w, 2 * period(q), q) == 1


def strikes(q, w, j):
    m = 6 * pow(3, j, q) * w % q
    return (m * m) % q == 1


def meets_scan(q, w):
    return any(strikes(q, w, j) for j in range(2 * q))


def first_strike(q, w):
    for j in range(2 * q):
        if strikes(q, w, j):
            return j
    return None


# ---------------------------------------------------------------- C2: w_6
small = set()
for Pp in range(1, 7):
    for q in factorint(9 ** Pp - 1):
        if q >= 5:
            small.add(q)
small = sorted(small)
P("== C2: gears of period <= 6:", [(q, period(q)) for q in small])
w6 = None
w = 1
while w6 is None:
    if all(not meets_rule(q, w) for q in small):
        w6 = w
    w += 1
scan_ok = all(not meets_scan(q, w6) for q in small)
P("least w met by no gear of period <= 6: w_6 =", w6, "| direct scan agrees:", scan_ok)
P("prediction 770:", "held" if w6 == 770 else "REFUTED")
for q in small:
    met = sorted(x for x in range(q) if meets_rule(q, x))
    P(f"  q = {q}, P = {period(q)}, classes of w met (mod q): {met}")
P()

rays = [1, 5, 7, 11, 35, 385, 401, w6]
J = 12

# ---------------------------------------------------------------- Table A
P("== Table A: positions M_j = 6 * 3^j * w, j = 0..12")
P("columns: j, M_j, window (w < 6*3^j - 2), level (min depth over the support), cap v_3(M) - 1, twin,")
P("then each member's complete factorization, then per prime: q^e, member (L = M-1, R = M+1), period P, depth d,")
P("side, and 'first' or 'recur@i' (earliest earlier position struck)")
summary = {}
pred_twin = {1: {0, 1}, 5: {0, 2, 3}, 7: {0}, 11: {1}, 35: set(), 385: {0}, 401: set(), w6: set()}
c3_exc_pred = 0
c3_first_P = 0
c3_no_first = []
c4_exc = 0
c4_deep = []
c4_prime_members = []
total_strikes = 0
total_recur = 0
total_first = 0
blockers = []
iv_exc = 0
rows = {}
for w in rays:
    P(f"-- ray w = {w}")
    supp = []
    twins = set()
    for j in range(J + 1):
        M = 6 * 3 ** j * w
        fL = factorint(M - 1)
        fR = factorint(M + 1)
        s = set(fL) | set(fR)
        supp.append(s)
        win = w < 6 * 3 ** j - 2
        lev = min(depth(q) for q in s)
        cap = v3(M) - 1
        tw = isprime(M - 1) and isprime(M + 1)
        if tw:
            twins.add(j)
        rows[(w, j)] = (M, s, win, tw)
        fl = " * ".join(f"{q}^{e}" if e > 1 else f"{q}" for q, e in sorted(fL.items()))
        fr = " * ".join(f"{q}^{e}" if e > 1 else f"{q}" for q, e in sorted(fR.items()))
        P(f"j={j:2d} M={M} window={'Y' if win else 'n'} level={lev} cap={cap} twin={'Y' if tw else 'n'}"
          f" | M-1 = {fl} | M+1 = {fr}")
        earlier = set().union(*supp[:j]) if j else set()
        pred = set()
        for i in range(j):
            for q in supp[i]:
                if (j - i) % period(q) == 0:
                    pred.add(q)
        actual_recur = s & earlier
        exc = pred ^ actual_recur
        c3_exc_pred += len(exc)
        if exc:
            P("   C3 EXCEPTION", sorted(exc))
        firsts = s - earlier
        if j >= 1 and not firsts:
            c3_no_first.append((w, j))
        parts = []
        for q in sorted(s):
            mem = "L" if q in fL else "R"
            e = fL.get(q, 0) + fR.get(q, 0)
            ii = [i for i in range(j) if q in supp[i]]
            tag = f"recur@{ii[0]}" if ii else "first"
            total_strikes += 1
            if ii:
                total_recur += 1
            else:
                total_first += 1
                if period(q) <= j:
                    c3_first_P += 1
            parts.append(f"{q}^{e}{mem}(P={period(q)},d={depth(q)},{side(q)},{tag})")
            if win and not ii and depth(q) >= j:
                c4_deep.append((w, j, q))
                is_member = (q == M - 1 and isprime(M - 1)) or (q == M + 1 and isprime(M + 1))
                if not is_member:
                    c4_exc += 1
            if not ii and depth(q) < j:
                # (iv): a first appearance that is not deep at j has P > j and v_3(P) <= j
                if not (period(q) > j and v3(period(q)) <= j):
                    iv_exc += 1
        P("   " + "  ".join(parts))
        if win:
            if isprime(M - 1):
                c4_prime_members.append((w, j, M - 1))
            if isprime(M + 1):
                c4_prime_members.append((w, j, M + 1))
            if not tw:
                typeA = sorted(q for q in s if period(q) <= j)
                typeB = sorted(q for q in s if period(q) > j and depth(q) < j)
                blockers.append((w, j, typeA, typeB))
    summary[w] = twins
    P(f"   twin positions: {sorted(twins)}; predicted {sorted(pred_twin[w])}:"
      f" {'held' if twins == pred_twin[w] else 'REFUTED'}")
    P()

P("== C1 twin positions")
for w in rays:
    P(f"w = {w}: {sorted(summary[w])} predicted {sorted(pred_twin[w])}"
      f" {'held' if summary[w] == pred_twin[w] else 'REFUTED'}")
P()
P("== C3")
P("strikes (prime entries) in Table A:", total_strikes, "recurring:", total_recur, "first appearances:", total_first)
P("recurring strikes not predicted by R1 from earlier rows, or predicted and absent:", c3_exc_pred)
P("first appearances with P <= j:", c3_first_P)
P("positions j >= 1 with no first appearance:", len(c3_no_first), c3_no_first)
P()
P("== C4 deep first appearances at window positions")
P("deep (d >= j) first appearances at window positions:", len(c4_deep), c4_deep)
P("prime members at window positions:", len(c4_prime_members), c4_prime_members)
P("deep first appearances that are not a prime member:", c4_exc)
P("(iv) first appearances not deep at j with P <= j or v_3(P) > j:", iv_exc)
P()
P("== Blockers of the non-twin window positions: type A = gears of period <= j; type B = gears of period > j not deep at j")
for w, j, A, B in blockers:
    P(f"w = {w}, j = {j}: A = {[(q, period(q)) for q in A]}  B = {[(q, period(q), depth(q)) for q in B]}")
nA = sum(1 for b in blockers if b[2])
nBonly = sum(1 for b in blockers if not b[2])
P("window positions not twin:", len(blockers), "with a type A gear:", nA, "with type B gears only:", nBonly)
P()

# ---------------------------------------------------------------- C7 cleared ray
P("== C7 cleared ray w_6 =", w6)
bad = 0
for i in range(J + 1):
    for j in range(i + 1, min(J, i + 6) + 1):
        a = (6 * 3 ** i * w6) ** 2 - 1
        b = (6 * 3 ** j * w6) ** 2 - 1
        if gcd(a, b) != 1:
            bad += 1
            P("  pair", i, j, "gcd", gcd(a, b))
P("pairs at distance <= 6 with a common factor:", bad)
present = sorted({q for j in range(J + 1) for q in rows[(w6, j)][1] if q in small})
P("gears of period <= 6 present in its rows:", present)
P()

# ---------------------------------------------------------------- C8 twin blocks
P("== C8 twin positions and the periods of their members")
c8_exc = 0
for w in rays:
    for i in sorted(summary[w]):
        M = 6 * 3 ** i * w
        for p in (M - 1, M + 1):
            Pp = period(p)
            hit = [i + t * Pp for t in range(1, J + 1) if i + t * Pp <= J]
            twin_hit = [k for k in hit if rows[(w, k)][3]]
            ok = Pp > i and not twin_hit
            if not ok:
                c8_exc += 1
            P(f"w = {w}, i = {i}, member {p}: P = {Pp} (> i: {Pp > i}), class j = {i} mod {Pp};"
              f" positions <= 12 it strikes after i: {hit}; twin among them: {twin_hit}")
P("exceptions:", c8_exc)
P()
P("== The two cases 30 -> 90 and 270 -> 810 (ray w = 5)")
for j in range(0, 5):
    M, s, win, tw = rows[(5, j)]
    P(f"j = {j}, M = {M}, twin = {tw}, gears: {[(q, period(q), depth(q), side(q), first_strike(q, 5) % period(q)) for q in sorted(s)]}")
P()

# ---------------------------------------------------------------- Table B
P("== Table B: gears 5 <= q < 100")
P("q, P, d, side, 2P, 2P = q-1, classes of w met (direct count of w mod q), then per ray: class j0 mod P or '-'")
pred_every = {5, 7, 11, 17, 19, 23, 29, 31, 43, 47, 53, 59, 71, 79, 83, 89}
c5_count_exc = 0
c5_rule_exc = 0
every = set()
for q in primerange(5, 100):
    Pq = period(q)
    ncls = sum(1 for x in range(1, q) if meets_scan(q, x))
    if ncls != 2 * Pq:
        c5_count_exc += 1
    if 2 * Pq == q - 1:
        every.add(q)
    cells = []
    for w in rays:
        r = meets_rule(q, w)
        sc = meets_scan(q, w)
        if r != sc:
            c5_rule_exc += 1
        cells.append(f"w{w}:{first_strike(q, w)}" if sc else f"w{w}:-")
    P(f"q={q:2d} P={Pq:2d} d={depth(q)} {side(q)} 2P={2 * Pq:2d} every={'Y' if 2 * Pq == q - 1 else 'n'}"
      f" classes={ncls:2d} | " + " ".join(cells))
P("class-count exceptions (classes != 2P):", c5_count_exc)
P("rule (6w)^(2P) = 1 against direct scan, exceptions:", c5_rule_exc)
P("gears with 2P = q - 1:", sorted(every), "predicted:", sorted(pred_every),
  "held" if every == pred_every else "REFUTED")
P()

# ---------------------------------------------------------------- C6 period against depth
P("== C6 period against depth, primes 5 <= q < 20000")
c6a = c6b = c6c = c6d = 0
dist = {}
nprimes = 0
for q in primerange(5, 20000):
    nprimes += 1
    Pq = period(q)
    a = v3(Pq)
    b = v3(q - 1)
    if side(q) == "-" and a != 0:
        c6a += 1
    if a > b:
        c6b += 1
    if side(q) == "+":
        test = pow(3, (q - 1) // 3, q) != 1
        if (a == b) != test:
            c6c += 1
        if q < 5000:
            cubes = {pow(x, 3, q) for x in range(q)}
            if (3 in cubes) == test:
                c6d += 1
    key = (side(q), depth(q))
    dist.setdefault(key, {})
    dist[key][a] = dist[key].get(a, 0) + 1
P("primes:", nprimes)
P("- side with 3 | P:", c6a)
P("v_3(P) > v_3(q - 1):", c6b)
P("+ side: (v_3(P) = v_3(q - 1)) differs from (q does not divide 3^((q-1)/3) - 1):", c6c)
P("+ side, q < 5000: 'not divide' differs from '3 is not a cube' (direct search):", c6d)
P("distribution of v_3(P) by side and depth d: {v_3(P): count}")
for key in sorted(dist):
    P(f"  side {key[0]}, d = {key[1]}: {dict(sorted(dist[key].items()))}")
P()

# ---------------------------------------------------------------- tdr_sq and row_three
def Tc(x):
    return x ** 3 - 3 * x


def it(x, k):
    for _ in range(k):
        x = Tc(x)
    return x


def tdr(k, x):
    t = 1
    for i in range(k):
        y = it(x, i)
        t *= 3 * y * y - 3
    return t


bad = 0
for X in range(-30, 31):
    for k in range(0, 4):
        if 9 ** k * (it(X, k) ** 2 - 4) != (X * X - 4) * tdr(k, X) ** 2:
            bad += 1
P("== R4 (d) identity 9^k (T^k(X)^2 - 4) = (X^2 - 4) tdr(k, X)^2, X = -30..30, k = 0..3, exceptions:", bad)
bad = 0
nrows = 0
for n in range(1, 6):
    X = 6 * n
    for k in (1, 2):
        Y = it(X, k)
        for q in factorint(Y * Y - 1):
            if q < 5:
                continue
            nrows += 1
            if ((X * X - 4) * tdr(k, X) ** 2 + 3 * 9 ** k) % q != 0:
                bad += 1
P("rows q | T^k(6n)^2 - 1, n = 1..5, k = 1, 2 (complete factorizations):", nrows,
  "| q not dividing (X^2 - 4) tdr^2 + 3 * 9^k:", bad)
P()
P("factorization cap: none; every factorization above is complete (sympy factorint)")

open("session134b_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[-60:]))
