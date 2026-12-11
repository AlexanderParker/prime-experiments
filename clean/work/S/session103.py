"""Session 103 checks: mirror walks of the two legs landing on one twin column.
C1: the tooth law. y with 1 - 6y | N_k and 1 + 6y | N'_k  iff  (36y^2 - 1) | m_k - y; size law; landings above R.
C2: same-word mirrored pairs of walks through prime rows (length 1..3), left start a row of N_k, right start
    p'* = 2 c0 - p* (c0 = 1 + 6 wsg wC) a row of N'_k, reflected rows prime.
C3: the walk trees of N_1 and N'_1 (all depths, prime rows >= 5): twin pairs reached above R, per leg and in common.
Walk step: from a row P* (signed, 1 mod 6), mirror slot E = 2 - P*, next row r* (a prime >= 5 of E, signed), cofactor
s = E / r*, column k = (1 - s) / 6. End member of a walk = mirror slot of its last row."""
from sympy import factorint, isprime, divisors

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


FAC = {}


def fac(m):
    m = abs(m)
    if m not in FAC:
        FAC[m] = factorint(m)
    return FAC[m]


def signed(p):
    return p if p % 6 == 1 else -p


def consts(word):
    """wS, wsg, wC, wE of K56/K57 for a word of columns."""
    S, sg, C = 1, 1, 0
    for k in reversed(word):
        S, sg, C = (1 - 6 * k) * S, -sg, -sg * k + (1 - 6 * k) * C
    E = 2
    for k in reversed(word):
        E = 2 - (1 - 6 * k) * E
    return S, sg, C, E


twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(twins)}")

# ---------------- C1: the tooth law ----------------
c1_tests = c1_exc = size_exc = 0
landings = []
for n in twins:
    for k in (1, 2):
        if k == 2 and n > 20:
            continue
        Y = 6 * n
        for _ in range(k):
            Y = T(Y)
        m, N, Np = Y // 6, Y - 1, Y + 1
        for d in divisors(N):
            if d % 6 not in (1, 5):
                continue
            y = (1 - d) // 6 if d % 6 == 1 else (1 + d) // 6
            assert (1 - 6 * y) in (d, -d)
            right = Np % (1 + 6 * y) == 0
            tooth = (m - y) % (36 * y * y - 1) == 0 if y != 0 else True
            c1_tests += 1
            c1_exc += right != tooth
            if right and y != 0:
                if y != m and 36 * y * y - 1 > abs(m - y):
                    size_exc += 1
                a, b = abs(1 - 6 * y), abs(1 + 6 * y)
                both_prime = isprime(a) and isprime(b)
                landings.append((n, k, y, y == m, both_prime, min(a, b) > 6 * n + 2, (m - y) // (36 * y * y - 1)))
say(f"C1: columns tested (every y with 1 - 6y | N_k): {c1_tests}; tooth law disagrees with 1 + 6y | N'_k: {c1_exc}")
say(f"C1: mirror landings as rows (y != 0): {len(landings)}; size law fails: {size_exc}")
exact = [l for l in landings if l[3]]
say(f"C1: exact alignments (y = m_k, the level pair): {[(l[0], l[1]) for l in exact]}")
above = [l for l in landings if l[4] and l[5]]
say(f"C1: landings with both members prime above R: {[(l[0], l[1], l[2], 'exact' if l[3] else 'tooth j=' + str(l[6])) for l in above]}")
nontriv = [l for l in landings if not l[3]]
say(f"C1: non-exact landings (n, k, y, both prime, above R, j): {[(l[0], l[1], l[2], l[4], l[5], l[6]) for l in nontriv][:40]}")
say(f"C1: non-exact landings with both members prime: {sum(1 for l in nontriv if l[4])}; of these above R: "
    f"{sum(1 for l in nontriv if l[4] and l[5])}")


# ---------------- C2: same-word mirrored pairs ----------------
def walks_from(ps, maxlen):
    """All walks through prime rows from signed row ps, lengths 1..maxlen: (word, rows, cofactors)."""
    res = []
    frontier = [([], [ps], [])]
    for _ in range(maxlen):
        nxt = []
        for word, rows, cofs in frontier:
            E = 2 - rows[-1]
            for r in fac(E):
                if r < 5:
                    continue
                rs = signed(r)
                s = E // rs
                nxt.append((word + [(1 - s) // 6], rows + [rs], cofs + [s]))
        res.extend(nxt)
        frontier = nxt
    return res


c2_walks = c2_kept = c2_ident = c2_twin_exc = 0
kept = []
for n in twins:
    for k in (1, 2):
        if (k == 2 and n > 20):
            continue
        Y = 6 * n
        for _ in range(k):
            Y = T(Y)
        N, Np = Y - 1, Y + 1
        for p in fac(N):
            if p < 5:
                continue
            ps = signed(p)
            for word, rows, cofs in walks_from(ps, 3):
                c2_walks += 1
                S, sg, C, E = consts(word)
                y = (1 - rows[-1]) // 6
                x = (1 - ps) // 6
                xbar = -sg * C
                c0 = 1 + 6 * sg * C
                # identities: start = xbar + wsg wS y; c0 = wE - wsg wS; center walk lands on column 0
                cent = [c0]
                for s in cofs:
                    cent.append((2 - cent[-1]) // s)
                c2_ident += (x != xbar + sg * S * y) + (c0 != E - sg * S) + (cent[-1] != 1)
                pps = 2 * c0 - ps
                if abs(pps) < 5 or not isprime(abs(pps)) or Np % pps != 0:
                    continue
                refl = [2 * ci - Pi for ci, Pi in zip(cent, rows)]
                valid = all((2 - refl[i]) == cofs[i] * refl[i + 1] for i in range(len(cofs)))
                c2_ident += not valid
                if not all(isprime(abs(r)) and abs(r) >= 5 for r in refl):
                    continue
                c2_kept += 1
                a, b = abs(1 - 6 * y), abs(1 + 6 * y)
                c2_twin_exc += not (isprime(a) and isprime(b) and refl[-1] == 1 + 6 * y)
                kept.append((n, k, p, abs(pps), tuple(word), y, min(a, b) > 6 * n + 2))
say(f"C2: left walks of length 1..3 through prime rows: {c2_walks}; identity failures (center, c0, center walk "
    f"to column 0, reflected walk valid): {c2_ident}")
say(f"C2: kept mirrored pairs (right start a prime row of N'_k, reflected rows prime): {c2_kept}; not on a twin column: "
    f"{c2_twin_exc}")
say(f"C2: kept pairs (n, k, p, p', word, y, above R): {kept[:40]}")
say(f"C2: kept pairs above R: {sum(1 for q in kept if q[6])}")


# ---------------- C3: the walk trees of the two legs ----------------
def landing_set(ps, R):
    """Twin pairs (lo, hi) reached by the walk tree from signed row ps through prime rows >= 5; depth of first reach."""
    seen = {}
    stack = [(ps, 0)]
    visited = set()
    while stack:
        P, d = stack.pop()
        if P in visited:
            continue
        visited.add(P)
        E = 2 - P
        if isprime(abs(E)):
            pair = (min(abs(P), abs(E)), max(abs(P), abs(E)))
            if pair not in seen or seen[pair] > d:
                seen[pair] = d
            continue
        for r in fac(E):
            if r >= 5:
                stack.append((signed(r), d + 1))
    return seen


one_leg = both_same = 0
one_leg_d2 = 0
rows_per = []
blocked = []
meets = []
for n in twins:
    Y = T(6 * n)
    R = 6 * n + 2
    legs = {}
    for side, V in (("N", Y - 1), ("N'", Y + 1)):
        L = {}
        for p in fac(V):
            if p < 5:
                continue
            for pair, d in landing_set(signed(p), R).items():
                if pair not in L or L[pair] > d:
                    L[pair] = d
        legs[side] = {pr: d for pr, d in L.items() if pr[0] > R}
    a, b = legs["N"], legs["N'"]
    if a or b:
        one_leg += 1
    else:
        blocked.append(n)
    if any(d <= 2 for d in a.values()) or any(d <= 2 for d in b.values()):
        one_leg_d2 += 1
    common = set(a) & set(b)
    if common:
        both_same += 1
        meets.append((n, sorted(common)))
    rows_per.append((n, len(a), len(b)))
say(f"C3: twin bases n <= 300 at level 1 with a leg reaching a twin pair above R (any depth): {one_leg} of {len(twins)}")
say(f"C3: same, depth <= 2 (peer's count 39): {one_leg_d2}")
say(f"C3: bases with no leg reaching above R: {blocked}")
say(f"C3: bases where both legs reach the same twin pair above R: {both_same}; {meets}")
say(f"C3: pairs above R reached per base (n, left, right): {rows_per}")


# ---------------- C3 classification: why the two trees meet ----------------
def tree_paths(ps, target, path=None):
    """One walk (list of rows) from signed row ps to the twin pair target, or None."""
    path = (path or []) + [abs(ps)]
    E = 2 - ps
    if isprime(abs(E)):
        pair = (min(abs(ps), abs(E)), max(abs(ps), abs(E)))
        return path + [abs(E)] if pair == target else None
    for r in fac(E):
        if r >= 5:
            q = tree_paths(signed(r), target, path)
            if q:
                return q
    return None


bridge = other = 0
for n, common in meets:
    Y = T(6 * n)
    N, Np = Y - 1, Y + 1
    pN, pNp = isprime(N), isprime(Np)
    kind = "level pair twin" if pN and pNp else ("N prime" if pN else ("N' prime" if pNp else "both composite"))
    if pN or pNp:
        bridge += 1
    else:
        other += 1
    for pair in common:
        lp = [q for q in (tree_paths(signed(p), pair) for p in fac(N) if p >= 5) if q][0]
        rp = [q for q in (tree_paths(signed(p), pair) for p in fac(Np) if p >= 5) if q][0]
        say(f"C3 meet n={n} {kind}: N = {dict(fac(N))}, N' = {dict(fac(Np))}; pair {pair}; left path {lp}; "
            f"right path {rp}")
say(f"C3: meets with a prime leg (the bridge): {bridge}; with both legs composite: {other}")
pl = [n for n in twins if isprime(T(6 * n) - 1) or isprime(T(6 * n) + 1)]
say(f"C3: bases with a prime leg at level 1: {len(pl)}: {pl}")
say(f"C3: bases with a prime leg and no meet above R: {[n for n in pl if n not in dict(meets)]}")
nz = [q for q in kept if any(k != 0 for k in q[4])]
say(f"C2: kept pairs with a nonzero column in the word: {len(nz)}")

with open("session103_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
