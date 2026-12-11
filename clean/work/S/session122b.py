"""Session 122 checks on the table of session122.py (read from session122_out.txt; no refactoring needed):
1. gcd identity on every row: gcd(slot, L_opp) = gcd(t, L_opp) and gcd(slot, L) = gcd(slot, 1 - 6t).
2. Size bins: prime and composite slots by the size of the cofactor |1 - 6t| (in units of the floor 2*3^(k+1) - 1)
   and by the digits of |q*|. A size condition can force primality only if some bin holds prime slots alone.
3. Aligned twin pairs (both members rows of n at level k): observed per pair against the product of the residue
   counts (CRT independence of n mod p and n mod p + 2): expected = (#n with p a row) * (#n with p + 2 a row) / 300.
"""
import math
import sys
from collections import Counter, defaultdict

src = sys.argv[1]
out = open(sys.argv[2], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


rows = []
for line in open(src, encoding="utf-8"):
    if line.startswith("# ---------------- totals"):
        break
    if not line[:1].isdigit():
        continue
    f = line.split()
    n, tw, k, side, aL = int(f[0]), f[1] == "T", int(f[2]), f[3], int(f[4])
    qs, y, t, c, off, s = (int(v) for v in f[6:12])
    sp = f[13] == "P"
    al, cls = f[15], f[16]
    L = -aL if side == "-" else aL
    Lopp = 2 - L
    rows.append(dict(n=n, tw=tw, k=k, side=side, L=L, Lopp=Lopp, qs=qs, y=y, t=t, c=c, s=s, sp=sp, al=al, cls=cls))
pr("rows read:", len(rows))

# 1. gcd identity
bad = 0
for r in rows:
    if math.gcd(r["s"], r["Lopp"]) != math.gcd(r["t"], r["Lopp"]):
        bad += 1
    if math.gcd(r["s"], r["L"]) != math.gcd(r["s"], r["c"]):
        bad += 1
pr("gcd identity (gcd(slot, L_opp) = gcd(t, L_opp); gcd(slot, L) = gcd(slot, 1 - 6t)): exceptions", bad)
priv = Counter()
for r in rows:
    g = math.gcd(r["s"], r["Lopp"]) * math.gcd(r["s"], r["L"])
    p = abs(r["s"]) // g
    priv[(r["k"], "private part 1" if p == 1 else ("private part = |slot|" if g == 1 else "both parts"))] += 1
pr("slot split into the shared part (with the two legs) and the private part, rows by level:")
for key in sorted(priv):
    pr("  ", key, priv[key])

# 2. size bins (t != 0)
pr()
pr("size bins, rows with t != 0: prime slots / rows")
for k in (1, 2):
    fl = 2 * 3 ** (k + 1) - 1
    b1 = defaultdict(lambda: [0, 0])
    b2 = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["k"] != k or r["t"] == 0:
            continue
        ratio = abs(r["c"]) / fl
        e = int(math.floor(math.log10(ratio))) if ratio >= 1 else 0
        key1 = "|c| = floor" if abs(r["c"]) == fl else f"10^{e} <= |c|/floor < 10^{e + 1}"
        b1[key1][0] += r["sp"]
        b1[key1][1] += 1
        d = len(str(abs(r["qs"])))
        b2[d][0] += r["sp"]
        b2[d][1] += 1
    pr(f"level {k}, by cofactor size (floor {fl}):")
    for key in sorted(b1, key=lambda s: (s != "|c| = floor", s)):
        a, m = b1[key]
        pr(f"   {key}: {a}/{m}  composite {m - a}")
    pr(f"level {k}, by digits of |q*|:")
    for d in sorted(b2):
        a, m = b2[d]
        pr(f"   {d} digits: {a}/{m}  composite {m - a}")
allprime = [key for k in (1, 2) for key in []]

# 3. aligned twin pairs against the CRT product
pr()
pr("aligned twin pairs (both members rows of n at level k), observed against (#n with p a row)(#n with p+2 a row)/300")
rowsets = defaultdict(set)   # (k, |q|) -> set of n
for r in rows:
    rowsets[(r["k"], abs(r["qs"]))].add(r["n"])
seen = Counter()
for r in rows:
    if r["sp"] and r["al"] in ("opp", "same") and r["t"] != 0:
        p = min(abs(r["qs"]), abs(r["s"]))
        seen[(r["k"], p)] += 1
obs_pairs = Counter()
for (k, p), v in seen.items():
    obs_pairs[(k, p)] = v // 2
tot_o = tot_e = 0.0
for k in (1, 2):
    m = 3 ** (k + 1)
    pr(f"level {k} (pairs p, p + 2 with p = -1 mod {m}, both rows somewhere in the table):")
    ps = sorted(p for (kk, p) in rowsets if kk == k and (kk, p + 2) in rowsets and (p + 1) % m == 0)
    for p in ps:
        a, b = rowsets[(k, p)], rowsets[(k, p + 2)]
        both = len(a & b)
        exp = len(a) * len(b) / 300
        tot_o += both
        tot_e += exp
        pr(f"   ({p}, {p + 2}): rows of {len(a)} and {len(b)} bases; both {both}; expected {exp:.2f};"
           f" table aligned pairs {obs_pairs[(k, p)]}")
pr(f"total aligned pairs observed {tot_o:.0f}, expected {tot_e:.2f}")
out.close()
