"""Session 104 checks: the bridge across levels.
Gates: a prime r >= 5 dividing N_j or N'_j (j < K) divides Y_K + 2 (row of N_j) or Y_K - 2 (row of N'_j) for every K > j.
C1: cross-level arrow law (K65 fix_arrow_*): r | ps - 2 iff the congruence on the cofactor column, r coprime to c.
C2: gates as arrows of the whole legs (K65 gate_miss_*): 0.
C3: cross-level bridges at level K = 1, 2: a gate that is an arrow of a prime row of N_K and of a prime row of N'_K.
C4: walk trees of N_2 and N'_2 (all depths, prime rows >= 5): reach and meet above R, and the top common row of each meet.
C5: meet above R at level 1 or level 2.
Walk step: from a signed row P (1 mod 6), mirror slot E = 2 - P, next rows the primes >= 5 of E (signed)."""
import sys
import time
from math import gcd
from sympy import factorint, isprime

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


TREE = {}


def tree(P):
    """Walk tree from signed row P: (set of abs rows visited, set of twin pairs landed)."""
    if P in TREE:
        return TREE[P]
    E = 2 - P
    if isprime(abs(E)):
        res = ({abs(P)}, {(min(abs(P), abs(E)), max(abs(P), abs(E)))})
    else:
        rows, lands = {abs(P)}, set()
        for r in fac(E):
            if r >= 5:
                a, b = tree(signed(r))
                rows |= a
                lands |= b
        res = (rows, lands)
    TREE[P] = res
    return res


sys.setrecursionlimit(10000)
twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(twins)}")

c1_tests = c1_exc = 0
c1_forms = {}
c2_hits = 0
c3 = {1: [], 2: []}
c3_one = {1: set(), 2: set()}
c4_reach, c4_meet, c4_info = [], [], []
lvl1_meet = set()
t0 = time.time()
for n in twins:
    R = 6 * n + 2
    Y = [6 * n]
    for _ in range(2):
        Y.append(T(Y[-1]))
    legs = {}
    for K in range(3):
        legs[(K, "N")] = [p for p in fac(Y[K] - 1) if p >= 5]
        legs[(K, "N'")] = [p for p in fac(Y[K] + 1) if p >= 5]
    for K in (1, 2):
        Z = Y[K]
        gates = [(r, j, side) for j in range(K) for side in ("N", "N'") for r in legs[(j, side)]]
        splits = {}
        for side, V in (("L", -(Z - 1)), ("R", Z + 1)):
            sp = []
            for p in legs[(K, "N" if side == "L" else "N'")]:
                ps = signed(p)
                c = V // ps
                assert ps * c == V and c % 6 == 1
                sp.append((ps, c, (1 - c) // 6))
            splits[side] = sp
        bridge_rows = []
        for r, j, gside in gates:
            # gate sign: row of N_j divides Z + 2; row of N'_j divides Z - 2
            assert (Z + 2) % r == 0 if gside == "N" else (Z - 2) % r == 0
            arrow = {}
            for side in ("L", "R"):
                arrow[side] = False
                for ps, c, t in splits[side]:
                    if gcd(r, c) != 1:
                        continue
                    crossed = (gside == "N") == (side == "R")
                    cong = (4 * t - 1) % r == 0 if crossed else (12 * t + 1) % r == 0
                    hit = (ps - 2) % r == 0
                    c1_tests += 1
                    c1_exc += hit != cong
                    key = ("crossed 4t=1" if crossed else "same 12t=-1")
                    c1_forms[key] = c1_forms.get(key, 0) + 1
                    if hit and isprime(abs(ps)):
                        arrow[side] = True
            # C2: whole legs
            if (-(Z - 1) - 2) % r == 0 or ((Z + 1) - 2) % r == 0:
                c2_hits += 1
            if arrow["L"] or arrow["R"]:
                c3_one[K].add(n)
            if arrow["L"] and arrow["R"]:
                _, lands = tree(signed(r))
                above = sorted(p for p in lands if p[0] > R)
                bridge_rows.append((r, j, gside, above))
        if bridge_rows:
            c3[K].append((n, bridge_rows))
    # C4 trees at level 1 and 2
    for K in (1, 2):
        sets = {}
        for side in ("N", "N'"):
            rows, lands = set(), set()
            for p in legs[(K, side)]:
                a, b = tree(signed(p))
                rows |= a
                lands |= b
            sets[side] = (rows, {q for q in lands if q[0] > R})
        reach = bool(sets["N"][1] or sets["N'"][1])
        common = sets["N"][1] & sets["N'"][1]
        if K == 1 and common:
            lvl1_meet.add(n)
        if K == 2:
            if reach:
                c4_reach.append(n)
            pN, pNp = isprime(Y[2] - 1), isprime(Y[2] + 1)
            info = None
            if common:
                c4_meet.append(n)
                # top common rows whose own tree lands on a common pair above R
                crow = sets["N"][0] & sets["N'"][0]
                good = [r for r in crow if (tree(signed(r))[1] & common)]
                top = max(good)
                cat = []
                if top in legs[(2, "N")] or top in legs[(2, "N'")]:
                    cat.append("row of a level-2 leg")
                if any(top in legs[(j, s)] for j in (0, 1) for s in ("N", "N'")):
                    cat.append("gate")
                if not cat:
                    cat.append("other")
                info = (n, "N prime" if pN else ("N' prime" if pNp else "both composite"), top, cat, sorted(common)[:4])
                c4_info.append(info)
    say(f"n={n} done ({time.time() - t0:.1f}s); level-2 legs N: {legs[(2, 'N')]}, N': {legs[(2, chr(78) + chr(39))]}")

say("")
say(f"C1: cross-level arrow tests (gate, prime row of a later leg, gate coprime to cofactor): {c1_tests}; "
    f"exceptions: {c1_exc}; by form: {c1_forms}")
say(f"C2: gates that are arrows of a whole later leg: {c2_hits}")
for K in (1, 2):
    say(f"C3 level {K}: bases with a one-sided cross-level arrow (a gate arrow of a prime row of one leg): "
        f"{len(c3_one[K])} of {len(twins)}")
    say(f"C3 level {K}: bases with a cross-level bridge (a gate arrow of a prime row of each leg): {len(c3[K])}: "
        f"{[(n, [(r, j, s, len(a)) for r, j, s, a in b]) for n, b in c3[K]]}")
    ab = [(n, [(r, a[:3]) for r, j, s, a in b if a]) for n, b in c3[K] if any(a for *_, a in b)]
    say(f"C3 level {K}: bridges whose gate tree reaches a twin pair above R: {len(ab)}: {ab}")
say(f"C4 level 2: bases with some leg reaching a twin pair above R: {len(c4_reach)} of {len(twins)}")
stopped = [23, 25, 33, 52, 70, 87, 95, 103, 137, 138, 172, 182, 213, 217, 238, 268]
say(f"C4 level 2: of the 16 bases stopped at level 1, reaching above R at level 2: "
    f"{[n for n in stopped if n in c4_reach]} ({sum(1 for n in stopped if n in c4_reach)})")
say(f"C4 level 2: bases where both legs meet above R: {len(c4_meet)}: {c4_meet}")
for info in c4_info:
    say(f"C4 meet: {info}")
pl2 = [n for n in twins if isprime(T(T(6 * n)) - 1) or isprime(T(T(6 * n)) + 1)]
say(f"C4 level 2: bases with a prime leg: {len(pl2)}: {pl2}")
say(f"C4 level 2: prime-leg bases with reach and no meet: {[n for n in pl2 if n in c4_reach and n not in c4_meet]}")
comp_meet = [i for i in c4_info if i[1] == "both composite"]
say(f"C4 level 2: meets with both legs composite: {len(comp_meet)}")
say(f"C5: level-1 meets: {len(lvl1_meet)}; level 1 or 2: {len(lvl1_meet | set(c4_meet))} of {len(twins)}")
say(f"C5: level-1 meets: {sorted(lvl1_meet)}; overlap with level 2: {sorted(lvl1_meet & set(c4_meet))}")
say(f"C5: bases with no meet above R at level 1 or 2: {[n for n in twins if n not in lvl1_meet | set(c4_meet)]}")
pl1 = [n for n in twins if isprime(T(6 * n) - 1) or isprime(T(6 * n) + 1)]
say(f"C5: bases with no prime leg at level 1 or 2: {[n for n in twins if n not in pl1 and n not in pl2]}")
say(f"C5: both-composite level-1 bases (31) meeting at level 2: "
    f"{[n for n in twins if not (isprime(T(6 * n) - 1) or isprime(T(6 * n) + 1)) and n in c4_meet]}")

# ---------------- C6: meets at any height with both legs composite ----------------
c6_tot = c6_meet = 0
c6_cat = {}
c6_low = {}
for n in twins:
    Y1 = T(6 * n)
    for K, Z in ((1, Y1), (2, T(Y1))):
        if isprime(Z - 1) or isprime(Z + 1):
            continue
        c6_tot += 1
        sets = {}
        for side, V in (("N", Z - 1), ("N'", Z + 1)):
            rows, lands = set(), set()
            for p in fac(V):
                if p >= 5:
                    a, b = tree(signed(p))
                    rows |= a
                    lands |= b
            sets[side] = (rows, lands)
        common = sets["N"][1] & sets["N'"][1]
        if not common:
            continue
        c6_meet += 1
        crow = sets["N"][0] & sets["N'"][0]
        if not crow:
            cat = "no shared row (opposite members of the pair)"
        else:
            top = max(crow)
            vals = {0: 6 * n, 1: Y1, 2: T(Y1)}
            lv = [(j, s) for j in range(K + 1) for s, e in (("N", -1), ("N'", 1)) if (vals[j] + e) % top == 0]
            cat = "gate" if any(j < K for j, s in lv) else ("row of a leg" if lv else "other")
        c6_cat[cat] = c6_cat.get(cat, 0) + 1
        hi = max(q[1] for q in common)
        c6_low[hi] = c6_low.get(hi, 0) + 1
say(f"C6: base-levels (levels 1, 2) with both legs composite: {c6_tot}; trees sharing a twin pair at any height: {c6_meet}")
say(f"C6: category of the highest shared row: {c6_cat}")
say(f"C6: highest shared pair (upper member: count): {dict(sorted(c6_low.items()))}")

# ---------------- C7: the base pair as a gate pair of every level ----------------
for K in (1, 2):
    one = both = 0
    ex = []
    for n in twins:
        Z = 6 * n
        for _ in range(K):
            Z = T(Z)
        base = (6 * n - 1, 6 * n + 1)
        hit = {}
        for side, V in (("N", Z - 1), ("N'", Z + 1)):
            lands = set()
            for p in fac(V):
                if p >= 5:
                    lands |= tree(signed(p))[1]
            hit[side] = base in lands
        one += hit["N"] or hit["N'"]
        both += hit["N"] and hit["N'"]
        if hit["N"] or hit["N'"]:
            ex.append((n, hit["N"], hit["N'"]))
    say(f"C7 level {K}: bases whose N or N' tree reaches the base pair: {one}; both trees: {both}; (n, N, N'): {ex}")
for K in (1, 2):
    lst = []
    for n in twins:
        Y = [6 * n]
        for _ in range(K):
            Y.append(T(Y[-1]))
        Z = Y[K]
        for side, V in (("L", -(Z - 1)), ("R", Z + 1)):
            for p in fac(V):
                if p < 5:
                    continue
                ps = signed(p)
                for j in range(K):
                    for gs, e in (("N", -1), ("N'", 1)):
                        for r in fac(Y[j] + e):
                            if r >= 5 and (ps - 2) % r == 0:
                                lst.append((n, side, p, r, j, gs))
    say(f"C7 level {K}: one-sided cross-level arrows (n, leg, row, gate, gate level, gate leg): {lst}")

with open("session104_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
