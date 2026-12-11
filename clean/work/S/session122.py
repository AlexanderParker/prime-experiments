"""Session 122, line S: the table on every base n = 1..300, levels 1 and 2, both legs, complete factoring.

For each row q of each leg L (L- = 1 - Y, L+ = Y + 1, Y = T^k(6n)):
  q* = +-q = 1 mod 6, column y = (1 - q*)/6, cofactor c = L/q* = 1 - 6t, offset 6tq* = q* - L,
  slot s = 2 - q* = L_opp - 6tq*, its complete factorization, and the row's rank among the rows of its leg
  (rank 1 = largest).
Then the pre-registered predictions P1-P8 of session122.md.
Every factorization is complete (python-flint fmpz.factor); no cap is used.
"""
import math
import sys
from collections import Counter, defaultdict

import flint

N_MAX = 300
LEVELS = (1, 2)
FCACHE = {}


def T(x):
    return x ** 3 - 3 * x


def factor(m):
    m = abs(m)
    if m in FCACHE:
        return FCACHE[m]
    if m == 1:
        FCACHE[m] = []
        return []
    f = [(int(p), int(e)) for p, e in flint.fmpz(m).factor()]
    f.sort()
    FCACHE[m] = f
    return f


def isprime(m):
    m = abs(m)
    return m > 1 and flint.fmpz(m).is_prime()


def fstr(f):
    return "*".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in f) if f else "1"


def ndig(m):
    return len(str(abs(m)))


def zprop(a1, n1, a2, n2):
    p1, p2 = a1 / n1, a2 / n2
    p = (a1 + a2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0
    return (p1 - p2) / se if se else 0.0


def zmean(x1, x2):
    m1, m2 = sum(x1) / len(x1), sum(x2) / len(x2)
    v1 = sum((v - m1) ** 2 for v in x1) / (len(x1) - 1)
    v2 = sum((v - m2) ** 2 for v in x2) / (len(x2) - 1)
    se = math.sqrt(v1 / len(x1) + v2 / len(x2))
    return m1, m2, (m1 - m2) / se if se else 0.0


out = open(sys.argv[1], "w", encoding="utf-8") if len(sys.argv) > 1 else sys.stdout


def pr(*a):
    print(*a, file=out)


rows = []          # one dict per row
legs = []          # one dict per leg
base_info = {}
exc = Counter()    # exceptions to the proved laws

for n in range(1, N_MAX + 1):
    twin = isprime(6 * n - 1) and isprime(6 * n + 1)
    X = 6 * n
    Y = X
    base_info[n] = {"twin": twin, "slot_levels": set(), "witness": False}
    for k in range(1, max(LEVELS) + 1):
        Y = T(Y)
        if k not in LEVELS:
            continue
        M = 2 * 3 ** (k + 1)
        floor = M - 1
        if Y % M != 0:
            exc["S1"] += 1
        Lm, Lp = 1 - Y, Y + 1
        fm, fp = factor(Lm), factor(Lp)
        rowset = {p for p, _ in fm} | {p for p, _ in fp}
        for side, L, Lopp, f in (("-", Lm, Lp, fm), ("+", Lp, Lm, fp)):
            ps = sorted((p for p, _ in f), reverse=True)
            legs.append({"n": n, "twin": twin, "k": k, "side": side, "L": L, "nrows": len(ps),
                         "prime": len(f) == 1 and f[0][1] == 1})
            for rank, p in enumerate(ps, 1):
                qs = p if p % 6 == 1 else -p
                y = (1 - qs) // 6
                c = L // qs
                assert c * qs == L and (1 - c) % 6 == 0
                t = (1 - c) // 6
                s = 2 - qs
                off = 6 * t * qs
                assert s == Lopp - off
                sf = factor(s)
                sp = len(sf) == 1 and sf[0][1] == 1
                al = "opp" if Lopp % s == 0 else ("same" if L % s == 0 else "-")
                above = n < abs(y)
                # proved laws (K83): S2 depth, S3 floors, alignment sizes
                if t % 3 ** k != 0 or y % 3 ** k != 0:
                    exc["S2"] += 1
                if abs(qs) < floor:
                    exc["S3row"] += 1
                if t != 0 and (abs(c) < floor or abs(L) < floor * abs(qs)):
                    exc["S3cof"] += 1
                if al == "opp" and t != 0 and not (abs(s) <= abs(t) and abs(qs) * (6 * abs(s) - 1) <= abs(L)):
                    exc["S4"] += 1
                if al == "same" and not (abs(qs) * abs(s) <= abs(L)):
                    exc["S5"] += 1
                if sp:
                    cls = "t0" if t == 0 else ("rowopp" if abs(s) in rowset and al == "opp" else
                                               ("rowsame" if abs(s) in rowset and al == "same" else "private"))
                    if cls in ("rowopp", "rowsame") and not (qs * qs - 2 * abs(qs) <= abs(L)):
                        exc["SL"] += 1
                    base_info[n]["slot_levels"].add(k)
                    if above:
                        base_info[n]["witness"] = True
                else:
                    cls = "-"
                # decided candidate divisors of the slot, by size: level-k rows of n up to sqrt|s|
                rt = math.isqrt(abs(s))
                decided = sum(1 for r in rowset if r <= rt)
                rows.append({"n": n, "twin": twin, "k": k, "side": side, "L": L, "rank": rank, "nr": len(ps),
                             "qs": qs, "y": y, "t": t, "c": c, "off": off, "s": s, "sf": sf, "sp": sp,
                             "al": al, "above": above, "cls": cls, "Lopp": Lopp, "rt": rt, "dec": decided})

# ---------------------------------------------------------------- the table in full
pr("# Session 122 table: n = 1..300, levels 1, 2, both legs; complete factoring (no cap)")
pr("# columns: n tw k leg |L| rank/nrows q* y t cofactor=1-6t offset=6tq* slot=2-q* slot_factorization "
   "P(slot prime) A(above n) align class digits(L_opp,offset,slot) decided(rows<=sqrt|slot|) sqrt|slot|")
for r in rows:
    pr(r["n"], "T" if r["twin"] else ".", r["k"], r["side"], abs(r["L"]), f'{r["rank"]}/{r["nr"]}',
       r["qs"], r["y"], r["t"], r["c"], r["off"], r["s"], fstr(r["sf"]), "P" if r["sp"] else ".",
       "A" if r["above"] else ".", r["al"], r["cls"],
       f'{ndig(r["Lopp"])},{ndig(r["off"]) if r["off"] else 0},{ndig(r["s"])}', r["dec"], r["rt"])

pr()
pr("# ---------------- totals")
pr("bases", N_MAX, "twin", sum(1 for b in base_info.values() if b["twin"]), "legs", len(legs), "rows", len(rows),
   "factorizations (distinct |m|)", len(FCACHE), "cap: none")
pr("exceptions to the proved laws:", dict(exc) if exc else "none",
   "(checked: S1 tower depth, S2 3^k | y and 3^k | t, S3 floors, S4 opposite alignment size, S5 same-leg "
   "alignment size, SL)")

# ---------------------------------------------------------------- P1-P4: twin bases against the other bases
pr()
pr("# ---------------- P1-P4: twin bases (T) against the other bases (O)")
for k in LEVELS:
    lt = [l["nrows"] for l in legs if l["k"] == k and l["twin"]]
    lo = [l["nrows"] for l in legs if l["k"] == k and not l["twin"]]
    m1, m2, z = zmean(lt, lo)
    pr(f"P1 level {k}: rows per leg T {m1:.3f} (legs {len(lt)})  O {m2:.3f} (legs {len(lo)})  z {z:+.2f}")
lt = [l["nrows"] for l in legs if l["twin"]]
lo = [l["nrows"] for l in legs if not l["twin"]]
m1, m2, z = zmean(lt, lo)
pr(f"P1 both levels: rows per leg T {m1:.3f}  O {m2:.3f}  z {z:+.2f}")
for k in LEVELS + (0,):
    sel = [l for l in legs if (k == 0 or l["k"] == k)]
    a1 = sum(1 for l in sel if l["twin"] and l["prime"]); n1 = sum(1 for l in sel if l["twin"])
    a2 = sum(1 for l in sel if not l["twin"] and l["prime"]); n2 = sum(1 for l in sel if not l["twin"])
    pr(f"P2 {'level ' + str(k) if k else 'both levels'}: prime legs T {a1}/{n1}  O {a2}/{n2}  "
       f"z {zprop(a1, n1, a2, n2):+.2f}")
for k in LEVELS + (0,):
    sel = [r for r in rows if (k == 0 or r["k"] == k)]
    a1 = sum(1 for r in sel if r["twin"] and r["sp"]); n1 = sum(1 for r in sel if r["twin"])
    a2 = sum(1 for r in sel if not r["twin"] and r["sp"]); n2 = sum(1 for r in sel if not r["twin"])
    pr(f"P3 {'level ' + str(k) if k else 'both levels'}: prime-slot rows T {a1}/{n1}  O {a2}/{n2}  "
       f"z {zprop(a1, n1, a2, n2):+.2f}")
a1 = sum(1 for b in base_info.values() if b["twin"] and b["witness"]); n1 = sum(1 for b in base_info.values() if b["twin"])
a2 = sum(1 for b in base_info.values() if not b["twin"] and b["witness"]); n2 = N_MAX - n1
pr(f"P4: bases with a prime-slot row above n at level 1 or 2: T {a1}/{n1}  O {a2}/{n2}  z {zprop(a1, n1, a2, n2):+.2f}")
for k in LEVELS:
    a1 = sum(1 for b in base_info.values() if b["twin"] and k in b["slot_levels"])
    a2 = sum(1 for b in base_info.values() if not b["twin"] and k in b["slot_levels"])
    pr(f"    slotRow n {k} (any size): T {a1}/{n1}  O {a2}/{n2}  z {zprop(a1, n1, a2, n2):+.2f}")
both = sum(1 for b in base_info.values() if b["slot_levels"] == {1, 2})
none = [n for n, b in base_info.items() if not b["slot_levels"]]
pr(f"    slotRow at both levels: {both} bases; at neither level: {len(none)} bases: {none}")
nowit = [n for n, b in base_info.items() if not b["witness"]]
pr(f"    bases with no prime-slot row above n at levels 1, 2 ({len(nowit)}): {nowit}")
pr("    of these, twin bases:", [n for n in nowit if base_info[n]["twin"]])

# ---------------------------------------------------------------- P6, P7: classes of prime slots
pr()
pr("# ---------------- P6, P7: the prime slots by class (t0 = prime leg; rowopp / rowsame = the slot is a level-k "
   "row of n on the opposite / same leg; private = otherwise)")
cc = Counter((r["k"], r["cls"]) for r in rows if r["sp"])
for k in LEVELS:
    pr(f"level {k}:", {c: cc[(k, c)] for c in ("t0", "rowopp", "rowsame", "private")})
tot = sum(1 for r in rows if r["sp"] and r["t"] != 0)
al = sum(1 for r in rows if r["sp"] and r["t"] != 0 and r["cls"] in ("rowopp", "rowsame"))
pr(f"P7: aligned share among prime slots with t != 0: {al}/{tot}")
pr("aligned prime slots with t != 0 (n, k, leg, q*, t, slot, |L| digits, q*^2-2|q*| <= |L|):")
for r in rows:
    if r["sp"] and r["t"] != 0 and r["cls"] in ("rowopp", "rowsame"):
        pr("  ", r["n"], r["k"], r["side"], r["qs"], r["t"], r["s"], ndig(r["L"]),
           r["qs"] ** 2 - 2 * abs(r["qs"]) <= abs(r["L"]))
pr("all slot alignments (any slot, prime or not), by level and t = 0 / t != 0:")
ac = Counter((r["k"], r["al"], r["t"] == 0) for r in rows)
for key in sorted(ac):
    pr("  ", key, ac[key])

# ---------------------------------------------------------------- P8 and the least rows of each level
pr()
pr("# ---------------- P8: the least rows; residues of n mod q at which q is a row of level exactly k")


def level_of(q, X):
    """Exact level j >= 1 at which the prime q divides a leg of the tower of X, or None (levels <= 12)."""
    y = X % q
    for j in range(1, 13):
        y = (y ** 3 - 3 * y) % q
        if y == 1 or y == q - 1:
            return j
    return None


for k in LEVELS:
    M = 2 * 3 ** (k + 1)
    cands = []
    v = 1
    while len(cands) < 8:
        for qs in (1 - v * M, 1 + v * M):
            if isprime(qs):
                cands.append(qs)
        v += 1
    pr(f"level {k}: the signed rows 1 mod {M} that are prime, smallest |q*| first: {cands}")
    for qs in cands:
        q = abs(qs)
        res = sorted(r for r in range(q) if level_of(q, 6 * r) == k)
        cnt = sum(1 for n in range(1, N_MAX + 1) if n % q in set(res))
        obs = sorted({r["n"] for r in rows if r["k"] == k and abs(r["qs"]) == q})
        slot = 2 - qs
        pr(f"  q* = {qs}: residues of n mod {q} with q a row of level {k}: {len(res)} (predicted {2 * 3 ** k}"
           f" when 3^{k + 1} | q -+ 1): {res}; bases n <= {N_MAX}: {cnt} by residue, {len(obs)} in the table;"
           f" slot {slot} = {fstr(factor(slot))} {'prime' if isprime(slot) else 'composite'}")
        if len(obs) != cnt:
            pr("    MISMATCH table against residues")

# ---------------------------------------------------------------- the size coordinate
pr()
pr("# ---------------- size coordinate: the largest row of each leg, its cofactor, the smallest |cofactor|")
for k in LEVELS:
    floor = 2 * 3 ** (k + 1) - 1
    comp = [l for l in legs if l["k"] == k and not l["prime"]]
    mins = []
    for l in comp:
        rr = [r for r in rows if r["n"] == l["n"] and r["k"] == k and r["side"] == l["side"]]
        top = min(rr, key=lambda r: r["rank"])
        mins.append(abs(top["c"]))
    at_floor = sum(1 for m in mins if m == floor)
    bins = Counter()
    for m in mins:
        b = "= floor" if m == floor else ("< 10*floor" if m < 10 * floor else ("< 10^3*floor" if m < 1000 * floor
                                                                              else ">= 10^3*floor"))
        bins[b] += 1
    pr(f"level {k}: composite legs {len(comp)}, prime legs {sum(1 for l in legs if l['k'] == k and l['prime'])};"
       f" floor 2*3^{k + 1}-1 = {floor}; smallest |cofactor| (the largest row's) min {min(mins)},"
       f" legs at the floor {at_floor}; bins {dict(bins)}")
pr()
pr("# ---------------- the slot as L_opp - 6tq*: digits of the two terms and of the difference (t != 0 rows)")
for k in LEVELS:
    d = Counter((ndig(r["Lopp"]) - ndig(r["s"])) for r in rows if r["k"] == k and r["t"] != 0)
    pr(f"level {k}: cancelled digits (digits(L_opp) - digits(slot)) -> number of rows: {dict(sorted(d.items()))}")
pr()
pr("# ---------------- decided candidate divisors of the slot, by size (t != 0 rows)")
for k in LEVELS:
    sel = [r for r in rows if r["k"] == k and r["t"] != 0]
    dd = Counter(r["dec"] for r in sel)
    pr(f"level {k}: rows {len(sel)}; number of level-k rows of n up to sqrt|slot| -> rows: {dict(sorted(dd.items()))};"
       f" sqrt|slot| from {min(r['rt'] for r in sel)} to {max(r['rt'] for r in sel)}")
if out is not sys.stdout:
    out.close()
