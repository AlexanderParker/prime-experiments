"""Session 123, part 1: the level map on the slot factors, against the population-A null.

Input: the session-122 table (session122_out.txt): n = 1..300, levels 1, 2, 2954 rows, slot factorizations complete.
For every row with t != 0 (c != 1) and every prime factor d >= 5 of its slot (twin bases: d != 6n -+ 1, as in S121):
  place of d in the tower of X = 6n: pin (d | X^2 - 4), level j >= 0 with leg (d | T^j X - 1: minus, d | T^j X + 1:
  plus), or none. A level j >= 1 needs 3^(j+1) | d -+ 1 (K59 gate_depth), so j <= e - 1 with e = max v3(d -+ 1):
  the scan over levels is exact.
Null (population A, the bases at a fixed row, n mod d uniform over the allowed residues; WRITTEN in session 121):
  tot = d - 2 (twin bases: X != +-1) or d (other bases);
  P(pin) = 2/tot; P(level 0, each leg) = 1/tot (other bases only); P(level j, each leg) = 3^j/tot for 1 <= j <= e - 1.
Bins relative to the row's level k: below (0 <= j < k), equal (j = k), above (j > k), none, pin; legs: same as the
row's leg, or opposite.
"""
import math
import sys
from collections import defaultdict

src, dst = sys.argv[1], sys.argv[2]
out = open(dst, "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


def isprime_small(m):
    if m < 2:
        return False
    for p in range(2, int(m ** 0.5) + 1):
        if m % p == 0:
            return False
    return True


def parse_f(s):
    f = []
    for part in s.split("*"):
        if "^" in part:
            p, e = part.split("^")
            f.append((int(p), int(e)))
        else:
            f.append((int(part), 1))
    return f


def place(d, X):
    """('pin', None, None) or ('lev', j, leg) or ('none', None, None)."""
    x = X % d
    if (x * x - 4) % d == 0:
        return ("pin", None, None)
    e = max(v3(d - 1), v3(d + 1))
    y = x
    for j in range(0, max(e, 1)):
        if j > 0:
            y = (y * y * y - 3 * y) % d
        if y == 1:
            return ("lev", j, "-")
        if y == d - 1:
            return ("lev", j, "+")
    return ("none", None, None)


def null(d, twin):
    tot = d - 2 if twin else d
    e = max(v3(d - 1), v3(d + 1))
    p = {"pin": 2 / tot}
    lev = {}
    if not twin:
        lev[0] = 1 / tot          # per leg
    for j in range(1, e):
        lev[j] = 3 ** j / tot     # per leg
    return p, lev


facs = []
skipped_c1 = skipped_tw = 0
nrows = 0
for line in open(src, encoding="utf-8"):
    if line.startswith("# ---------------- totals"):
        break
    if not line[:1].isdigit():
        continue
    f = line.split()
    n, tw, k, side = int(f[0]), f[1] == "T", int(f[2]), f[3]
    qs, y, t, c = int(f[6]), int(f[7]), int(f[8]), int(f[9])
    nrows += 1
    sf = parse_f(f[12])
    for d, _ in sf:
        if d < 5:
            continue
        if c == 1:
            skipped_c1 += 1
            continue
        if tw and d in (6 * n - 1, 6 * n + 1):
            skipped_tw += 1
            continue
        kind, j, leg = place(d, 6 * n)
        facs.append(dict(n=n, tw=tw, k=k, side=side, d=d, t=t, c=c, kind=kind, j=j, leg=leg))
pr(f"rows read {nrows}; slot factors tested {len(facs)}; skipped: rows with c = 1 ({skipped_c1} factors), "
   f"d = 6n -+ 1 at twin bases ({skipped_tw})")

# L2: equal-k factors are the shared part
bad = 0
neq = 0
for r in facs:
    if r["kind"] == "lev" and r["j"] == r["k"]:
        neq += 1
        same = r["leg"] == r["side"]
        if same and r["c"] % r["d"] != 0:
            bad += 1
        if not same and r["t"] % r["d"] != 0:
            bad += 1
    else:
        if r["t"] % r["d"] == 0 or r["c"] % r["d"] == 0:
            bad += 1
pr(f"L2: equal-k factors {neq}; exceptions to (opposite leg iff d | t, same leg iff d | 1 - 6t): {bad}")


def bins_of(r):
    """observed bin label, and the null probability of every bin for this factor."""
    p, lev = null(r["d"], r["tw"])
    k = r["k"]
    probs = defaultdict(float)
    probs["pin"] = p["pin"]
    for j, pj in lev.items():
        rel = "below" if j < k else ("equal" if j == k else "above")
        probs[rel + "/same"] += pj
        probs[rel + "/opp"] += pj
    probs["none"] = 1 - sum(probs.values())
    if r["kind"] == "pin":
        ob = "pin"
    elif r["kind"] == "none":
        ob = "none"
    else:
        rel = "below" if r["j"] < k else ("equal" if r["j"] == k else "above")
        ob = rel + ("/same" if r["leg"] == r["side"] else "/opp")
    return ob, probs


BINS = ["pin", "below/same", "below/opp", "equal/same", "equal/opp", "above/same", "above/opp", "none"]


def test(sel, label):
    obs = defaultdict(int)
    ex = defaultdict(float)
    var = defaultdict(float)
    rowo = 0
    rowe = rowv = 0.0
    for r in sel:
        ob, probs = bins_of(r)
        obs[ob] += 1
        for b in BINS:
            ex[b] += probs[b]
            var[b] += probs[b] * (1 - probs[b])
        # S121 row bin: a level >= 1, not a pin
        pr1 = sum(2 * pj for j, pj in null(r["d"], r["tw"])[1].items() if j >= 1)
        rowe += pr1
        rowv += pr1 * (1 - pr1)
        if r["kind"] == "lev" and r["j"] >= 1:
            rowo += 1
    pr(f"{label}: {len(sel)} factors")
    for b in BINS:
        z = (obs[b] - ex[b]) / math.sqrt(var[b]) if var[b] > 0 else 0.0
        pr(f"   {b:11s} obs {obs[b]:5d}  exp {ex[b]:9.2f}  z {z:+.2f}")
    z = (rowo - rowe) / math.sqrt(rowv) if rowv > 0 else 0.0
    pr(f"   S121 row bin (a level >= 1): obs {rowo}  exp {rowe:.2f}  z {z:+.2f}")
    return z


pr()
pr("# The level map, against the population-A null (bins relative to the row's level k; leg same/opp as the row)")
zt = test([r for r in facs if r["tw"]], "G: twin bases (55), levels 1, 2 (gate against S121: 28 against 44.0)")
zo = test([r for r in facs if not r["tw"]], "other bases (245), levels 1, 2")
za = test(facs, "all bases (300), levels 1, 2")
for k in (1, 2):
    test([r for r in facs if r["k"] == k], f"all bases, level {k}")
    test([r for r in facs if r["k"] == k and r["tw"]], f"twin bases, level {k}")
    test([r for r in facs if r["k"] == k and not r["tw"]], f"other bases, level {k}")
test([r for r in facs if r["d"] < 1000], "all bases, d < 1000")
test([r for r in facs if r["d"] >= 1000], "all bases, d >= 1000")
pr()
pr("# Counterpoint check: the sample null. For each factor, the bin probabilities are the frequencies of its place over")
pr("# the bases n <= 300 of the same set (twin: 55, other: 245), i.e. population A restricted to the bases actually")
pr("# in the table. This removes the selection of the set (an other base has 6n - 1 or 6n + 1 composite, so small d")
pr("# divide 6n -+ 1 there more often than 1/d). Below is split into level 0 and levels 1..k-1.")
TW = [n for n in range(1, 301) if isprime_small(6 * n - 1) and isprime_small(6 * n + 1)]
OT = [n for n in range(1, 301) if n not in set(TW)]
scache = {}


def sbin(kind, j, leg, k, side):
    if kind == "pin":
        return "pin"
    if kind == "none":
        return "none"
    if j == 0:
        rel = "below0"
    elif j < k:
        rel = "below1+"
    else:
        rel = "equal" if j == k else "above"
    return rel + ("/same" if leg == side else "/opp")


SB = ["pin", "below0/same", "below0/opp", "below1+/same", "below1+/opp", "equal/same", "equal/opp", "above/same",
      "above/opp", "none"]


def sample_probs(r):
    key = (r["d"], r["tw"], r["k"], r["side"])
    if key in scache:
        return scache[key]
    pop = TW if r["tw"] else OT
    pop = [n for n in pop if not (r["tw"] and r["d"] in (6 * n - 1, 6 * n + 1))]
    cnt = defaultdict(int)
    for n in pop:
        kind, j, leg = place(r["d"], 6 * n)
        cnt[sbin(kind, j, leg, r["k"], r["side"])] += 1
    pr_ = {b: cnt[b] / len(pop) for b in SB}
    scache[key] = pr_
    return pr_


def stest(sel, label):
    obs = defaultdict(int)
    ex = defaultdict(float)
    var = defaultdict(float)
    for r in sel:
        obs[sbin(r["kind"], r["j"], r["leg"], r["k"], r["side"])] += 1
        ps = sample_probs(r)
        for b in SB:
            ex[b] += ps[b]
            var[b] += ps[b] * (1 - ps[b])
    pr(f"{label}: {len(sel)} factors")
    for b in SB:
        z = (obs[b] - ex[b]) / math.sqrt(var[b]) if var[b] > 0 else 0.0
        pr(f"   {b:13s} obs {obs[b]:5d}  exp {ex[b]:9.2f}  z {z:+.2f}")


for lab, sel in (("twin bases", [r for r in facs if r["tw"]]), ("other bases", [r for r in facs if not r["tw"]]),
                 ("all bases", facs)):
    stest(sel, "sample null, " + lab)
    for k in (1, 2):
        stest([r for r in sel if r["k"] == k], f"sample null, {lab}, level {k}")

pr()
pr(f"L3 decision inputs: S121 row bin z on the other bases {zo:+.2f}, on all bases {za:+.2f}, on the twin bases {zt:+.2f}")

pr()
pr("# Every slot factor at a level >= 1 (the S121 row bin), in full: n tw k leg(row) q-row-t d level leg(d) bin")
for r in facs:
    if r["kind"] == "lev" and r["j"] >= 1:
        ob, _ = bins_of(r)
        pr(r["n"], "T" if r["tw"] else ".", r["k"], r["side"], r["t"], r["d"], r["j"], r["leg"], ob)
pr()
pr("# Every slot factor at level 0 (d | 6n -+ 1, other bases), in full: n k leg(row) d leg(d)")
for r in facs:
    if r["kind"] == "lev" and r["j"] == 0:
        pr(r["n"], r["k"], r["side"], r["d"], r["leg"])
out.close()
