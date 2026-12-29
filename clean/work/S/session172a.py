"""Session 172, line S: the goal test of deepLine (K113).

deepLine: for every j there is a twin column y (1 - 6y and 1 + 6y prime) with 3^j | y.

Parts (bounded, one pass, levels 1..6 only):
  1. Sieve the integers up to 6 Y + 2 (Y = 10^7), list the twin columns y <= Y, read v_3(y).
  2. Count the twin columns of level >= j (3^j | y) below X = 10^3 .. 10^7, j = 0..6, against the size estimate
     E_j(X) = S * sum_{w <= X / 3^j} 1 / (ln(6 3^j w - 1) ln(6 3^j w + 1)),  S = 4 * 9/4 * prod_{p >= 5} (1 - 2/p)/(1 - 1/p)^2
     (the pair (a w - 1, a w + 1), a = 6 3^j: no local loss at 2 and 3, the twin factor at p >= 5). HEURISTIC.
  3. The least twin column t_j of level >= j for j = 1..6 against the record (session145.md 4.4), and the estimate's
     median first hit (E_j(X) = ln 2) for j = 1..10 against the record's t_1 .. t_10 (arithmetic only for j >= 7).
  4. The ray form of FW (RFW): the least q with 0.17 q ln^2 q < (q^2 - q) / (6 3^j) (the record's fit of the longest
     struck run, session47.md 1), j = 0..10, and the same ratio at the level's own floor q = F_j = 6 3^j - 1.
Output: session172a_out.txt
"""
import math
import numpy as np

Y = 10 ** 7
OUT = []


def pr(s=""):
    print(s)
    OUT.append(s)


def sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    s[4::2] = False
    for p in range(3, int(n ** 0.5) + 1, 2):
        if s[p]:
            s[p * p::2 * p] = False
    return s


def v3(y):
    v = 0
    while y % 3 == 0:
        y //= 3
        v += 1
    return v


# the singular series
C2 = 1.0
isp = sieve(10 ** 6)
for p in range(3, 10 ** 6):
    if isp[p]:
        C2 *= p * (p - 2) / (p - 1) ** 2
S = 4.0 * 2.25 * (C2 / 0.75)
del isp

pr("# session172a: the goal test of deepLine")
pr()
pr(f"singular series of (a w - 1, a w + 1), a = 6 * 3^j: S = {S:.5f} (C2 = {C2:.6f}, primes below 10^6)")

s = sieve(6 * Y + 2)
ys = np.arange(1, Y + 1, dtype=np.int64)
tw = ys[s[6 * ys - 1] & s[6 * ys + 1]]
del s
lev = np.array([v3(int(y)) for y in tw], dtype=np.int8)
pr(f"twin columns y <= {Y}: {len(tw)} (members below {6 * Y + 2})")
pr()


def E(j, X):
    a = 6 * 3 ** j
    W = int(X // 3 ** j)
    if W < 1:
        return 0.0
    w = np.arange(1, W + 1, dtype=np.float64)
    return S * float(np.sum(1.0 / (np.log(a * w - 1) * np.log(a * w + 1))))


pr("## Part 2. Twin columns of level >= j below X, counted and estimated (COMPUTED count; HEURISTIC estimate)")
pr()
pr("| j | X | count | estimate E_j(X) | count / estimate | share of all twin columns below X | 3^-j |")
pr("|---|---|---|---|---|---|---|")
for j in range(0, 7):
    for e in range(3, 8):
        X = 10 ** e
        c = int(np.sum((tw <= X) & (lev >= j)))
        call = int(np.sum(tw <= X))
        est = E(j, X)
        ratio = c / est if est > 0 else float("nan")
        pr(f"| {j} | 10^{e} | {c} | {est:.1f} | {ratio:.3f} | {c / call:.5f} | {3.0 ** -j:.5f} |")
pr()

pr("## Part 3. The least twin column of level >= j")
pr()
REC = {1: 3, 2: 18, 3: 135, 4: 1620, 5: 7047, 6: 23328, 7: 30618, 8: 78732, 9: 78732, 10: 6200145}
pr("| j | t_j computed (y <= 10^7) | t_j record | members | t_j / 3^j | estimate's median first hit | E_j(t_j) |")
pr("|---|---|---|---|---|---|---|")


def median_hit(j):
    # least X (on a geometric grid refined by bisection) with E_j(X) >= ln 2
    lo, hi = 1.0, float(3 ** j)
    while E(j, hi) < math.log(2):
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if E(j, mid) >= math.log(2):
            hi = mid
        else:
            lo = mid
    return hi


for j in range(1, 11):
    if j <= 6:
        sel = tw[lev >= j]
        tc = int(sel[0])
        tcs = str(tc)
        mem = f"({6 * tc - 1}, {6 * tc + 1})"
        assert tc == REC[j], (j, tc)
    else:
        tcs = "not computed (level above 6)"
        tc = REC[j]
        mem = f"({6 * tc - 1}, {6 * tc + 1})"
    pr(f"| {j} | {tcs} | {REC[j]} | {mem} | {REC[j] / 3 ** j:.2f} | {median_hit(j):.0f} | {E(j, REC[j]):.3f} |")
pr()

pr("## Part 4. The ray form of FW: the gear range at which the ray window outgrows the record's run fit (HEURISTIC)")
pr()
pr("fit of the longest struck run (session47.md section 1, cards): J(q) ~ 0.17 q ln^2 q; ray window W_j(q) ~ (q^2 - q)/(6 3^j)")
pr()
pr("| j | least q with 0.17 q ln^2 q < (q^2 - q)/(6 3^j) | q^2 | t_j record | ratio fit/window at q = F_j = 6 3^j - 1 |")
pr("|---|---|---|---|---|")
for j in range(0, 11):
    q = 5
    while not (0.17 * q * math.log(q) ** 2 < (q * q - q) / (6 * 3 ** j)):
        q += 1
    F = 6 * 3 ** j - 1
    rF = 0.17 * F * math.log(F) ** 2 / ((F * F - F) / (6 * 3 ** j))
    pr(f"| {j} | {q} | {q * q} | {REC.get(j, '-')} | {rF:.2f} |")
pr()

with open("session172a_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
