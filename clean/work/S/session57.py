"""Session 57, line S: the covering deficit and the long runs (one tooth); the lift to the twin machine.

Parts (run from work/S; <cache> = scratch directory):
  DEF  <cache> <q>   the covering deficit of every band class of 2..q, split in four parts
  RUNS <cache> <q>   the runs longer than q on 2..q: the most aligned column, rows in phase, fixed columns
  TW   <cache>       two teeth: the table C(L, y) to 10^9 (sieve), the owner's runs, the gate
  TZ   <cache>       two teeth: theorem Z2 against the twin lemma at lengths below q
  TB   <cache>       two teeth: band classes, exact counts, the identity, the cut-share forms
  TC   <cache>       test cases: rows 5, 7; lemma K2 by enumeration; one tooth at ln q = 340
"""
import math
import os
import sys
import time
from collections import Counter

import numpy as np

T0 = time.time()
EG = 0.5772156649015329


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def primes_small(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return [int(x) for x in np.flatnonzero(s)]


def Kb(a, b):
    return a * math.log(a / b) + (1 - a) * (math.log1p(-a) - math.log1p(-b))


# ---------------------------------------------------------------- Part 1: DEF
def part_def(cache, q):
    rows = primes_small(q)
    dq = math.prod(1 - 1 / p for p in rows)
    print(f"== DEF: the covering deficit on 2..{q}, every band class with a free row ==")
    print("  parts: R = raised shares, U = rows used up, SF = the rows with an earlier column in the class of c_i "
          "(forced strike or certain miss); D = R + U + SF; need = C ln(1-delta) - L ln(1-d) - cost")
    bounds = [1] + rows
    lines = []
    tot_cells = 0
    worst_slack = math.inf
    used_major = 0
    big = 0
    for y1 in bounds:
        for y2 in rows:
            if y2 <= y1:
                continue
            bp = [p for p in rows if y1 < p <= y2]
            free = [p for p in rows if not (y1 < p <= y2)]
            if not free:
                continue
            cost = sum(math.log(p) for p in bp)
            delta = math.prod(1 - 1 / p for p in free)
            Lmax = 2 * q + 20
            fixed = [n for n in range(1, Lmax + 1) if all(n % p for p in bp)]
            # every phase tuple of the free rows (in chunks), as the class each row strikes (n = cls mod p)
            ntot = math.prod(free)
            strides = [math.prod(free[j + 1:]) for j in range(len(free))]
            nf = len(fixed)
            S_alive = np.zeros(nf + 1)
            S_m = np.zeros((nf, 3))
            CH = 4_000_000
            pf = np.array(free, dtype=np.float64)
            ln_ind = np.log1p(-1 / pf)
            seen_all = []
            sn = [np.zeros(p, dtype=bool) for p in free]
            for c in fixed:
                seen_all.append([s.copy() for s in sn])
                for j, p in enumerate(free):
                    sn[j][c % p] = True
            for a in range(0, ntot, CH):
                ids = np.arange(a, min(ntot, a + CH), dtype=np.int64)
                cls = np.stack([((ids // strides[j]) % p).astype(np.int16) for j, p in enumerate(free)], axis=1)
                del ids
                S_alive[0] += cls.shape[0]
                for i, c in enumerate(fixed):
                    if cls.shape[0] == 0:
                        break
                    seen = seen_all[i]
                    k = np.array([int(s.sum()) for s in seen])
                    rc = np.array([c % p for p in free])
                    new = np.array([not seen[j][rc[j]] for j in range(len(free))])
                    inR = np.stack([seen[j][cls[:, j]] for j in range(len(free))], axis=1)
                    hit = cls == rc[None, :]
                    with np.errstate(divide="ignore"):
                        ln_raise = np.where(pf - k > 1, np.log1p(-1 / np.maximum(pf - k, 1.0)), -np.inf)
                    nR = new[None, :] & ~inR
                    f1 = np.where(nR, ln_raise[None, :], ln_ind[None, :])
                    f2 = np.where(new[None, :] & inR, 0.0, f1)
                    forced = np.any(hit & ~new[None, :], axis=1)
                    f3 = np.where(~new[None, :], 0.0, f2)
                    with np.errstate(over="ignore", invalid="ignore"):
                        S_m[i, 0] += np.exp(f1.sum(axis=1)).sum()
                        S_m[i, 1] += np.exp(f2.sum(axis=1)).sum()
                        S_m[i, 2] += np.where(forced, 0.0, np.exp(f3.sum(axis=1))).sum()
                    keep = np.any(hit, axis=1)
                    cls = cls[keep]
                    S_alive[i + 1] += cls.shape[0]
                del cls
            for i in range(nf):
                assert abs((S_alive[i] - S_alive[i + 1]) - S_m[i, 2]) < 1e-6 * max(1.0, S_alive[i]), i
            acc = {}
            lnP = [0.0] * 5
            for i, c in enumerate(fixed):
                if S_alive[i] == 0:
                    break
                mus = [delta] + list(S_m[i, :2] / S_alive[i]) + [S_m[i, 1] / S_alive[i], S_m[i, 2] / S_alive[i]]
                for j in range(5):
                    lnP[j] += math.log1p(-mus[j]) if mus[j] < 1 else -math.inf
                L_next = fixed[i + 1] - 1 if i + 1 < len(fixed) else Lmax
                for L in range(c, L_next + 1):
                    if L >= q:
                        acc[L] = (i + 1, list(lnP), int(S_alive[i + 1]))
            fs = acc.pop("_f", 0.0)
            for L in sorted(acc):
                Cn, lp, alive = acc[L]
                if alive == 0:
                    continue
                parts = [lp[j] - lp[j - 1] for j in range(1, 5)]
                D = lp[4] - lp[0]
                need = Cn * math.log1p(-delta) - L * math.log1p(-dq) - cost
                ptrue = alive / ntot
                assert abs(math.log(ptrue) - lp[4]) < 1e-7
                tot_cells += 1
                slack = -need - D                               # >= 0: the class obeys the lemma
                worst_slack = min(worst_slack, slack)
                parts = [parts[0], parts[1], parts[2] + parts[3]]
                mags = [abs(x) for x in parts]
                if L >= q + 4:
                    big += 1
                    used_major += mags[1] >= 0.5 * sum(mags)
                lines.append((y1, y2, L, Cn, D, need, parts, slack))
    print(f"  {tot_cells} cells with a start left; least slack -need - D = {worst_slack:.4f} "
          f"({'every class obeys the lemma' if worst_slack >= 0 else 'A CLASS ABOVE THE LEMMA'})")
    print(f"  cells with L >= q + 4 where the rows used up carry at least half of |R| + |U| + |SF|: "
          f"{used_major} of {big}")
    mx = max(lines, key=lambda l: l[5])
    print(f"  largest need {mx[5]:.4f} at band ({mx[0]}, {mx[1]}], L = {mx[2]}; cells with need > 0: "
          f"{sum(1 for l in lines if l[5] > 0)}; largest D / need where need < 0: "
          f"{max(l[4] / l[5] for l in lines if l[5] < 0):.3f}")
    tots = np.array([l[6] for l in lines])
    print(f"  sums over the cells: R {tots[:, 0].sum():.2f}, U {tots[:, 1].sum():.2f}, SF {tots[:, 2].sum():.2f}; "
          f"D {sum(l[4] for l in lines):.2f}; cells with SF < 0: {int((tots[:, 2] < 0).sum())}, with U < 0: "
          f"{int((tots[:, 1] < 0).sum())}, with R > 0: {int((tots[:, 0] > 0).sum())}")
    print("  (y1, y2]  L  C   D       need     R       U       SF      slack")
    show = sorted(lines, key=lambda l: l[7])[:12]
    for l in show:
        y1, y2, L, Cn, D, need, p, sl = l
        print(f"  ({y1},{y2}] {L:3d} {Cn:3d} {D:8.3f} {need:8.3f} {p[0]:7.3f} {p[1]:7.3f} {p[2]:7.3f} {sl:8.3f}")
    # per band at its last length with a start left
    print("  each band at its last length with a start left:")
    lastL = {}
    for l in lines:
        lastL[(l[0], l[1])] = l
    for key in sorted(lastL):
        y1, y2, L, Cn, D, need, p, sl = lastL[key]
        print(f"    ({y1},{y2}] L = {L}: C = {Cn}, D = {D:.3f} (R {p[0]:.3f}, U {p[1]:.3f}, SF {p[2]:.3f}), "
              f"need {need:.3f}, slack {sl:.3f}")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- Part 1: RUNS
def part_runs(cache, q, gmin=None):
    rows = primes_small(q)
    P = math.prod(rows)
    print(f"== RUNS: the runs longer than q on 2..{q} (period {P:,}) ==")
    arr = np.ones(P, dtype=bool)
    for p in rows:
        arr[::p] = False
    op = np.flatnonzero(arr).astype(np.int64)
    del arr
    op = np.append(op, op[0] + P)
    g = np.diff(op)
    idx = np.flatnonzero(g >= (gmin if gmin else q + 2))
    res = {}
    for t in idx:
        a, gap = int(op[t]), int(g[t])
        cols = np.arange(a + 1, a + gap)
        prodv = np.ones(len(cols), dtype=np.float64)
        for p in rows:
            prodv *= np.where(cols % p == 0, p, 1)
        mx = prodv.max()
        cand = np.flatnonzero(prodv == mx)
        mid = (cols[0] + cols[-1]) / 2
        j = int(cand[np.argmin(np.abs(cols[cand] - mid))])
        c0 = int(cols[j])
        R = [p for p in rows if c0 % p == 0]
        free = [p for p in rows if c0 % p]
        fx = [int(n) for n in cols if all(int(n) % p for p in R)]
        one_each = all(sum(1 for n in fx if n % p == 0) <= 1 for p in free)
        ytop = 0
        for p in rows:
            if p in R:
                ytop = p
            else:
                break
        initial = R == [p for p in rows if p <= ytop]
        off = c0 - a - gap / 2
        key = gap
        e = res.setdefault(key, {"n": 0, "one": 0, "R": Counter(), "nfix": Counter(), "centred": 0})
        e["n"] += 1
        e["one"] += one_each
        e["R"][(tuple(R), initial)] += 1
        e["nfix"][len(fx)] += 1
        e["centred"] += abs(off) <= 0.5
    for gap in sorted(res, reverse=True):
        e = res[gap]
        Rs = "; ".join(f"{'rows up to ' + str(max(R)) if ini else 'rows ' + ','.join(map(str, R))} x{n}"
                       for (R, ini), n in e["R"].most_common(4))
        nf = ", ".join(f"{k}: {v}" for k, v in sorted(e["nfix"].items()))
        print(f"  gap {gap}: {e['n']:,} runs; most aligned column at the centre in {e['centred']:,}; rows in phase "
              f"{Rs}; fixed columns (count: runs) {nf}; free rows one each: {e['one']:,} "
              f"(a free row on two or more: {e['n'] - e['one']:,})")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- Part 2: two teeth
YMAX = 100_000
NMAX = 1_000_000_000
TWIN_Q = [10_007, 15_013, 20_011]


def W2(q):
    return (q * q - q) // 6


class Tw:
    """Exact sums over the primes 5..10^9 (two teeth); the bounds above 10^9."""

    def __init__(self, cache):
        pr = np.load(os.path.join(cache, "s54_primes.npy")).astype(np.int64)
        self.pr = pr[2:]                                   # primes >= 5
        pf = self.pr.astype(np.float64)
        self.c2 = np.cumsum(np.log1p(-2.0 / pf))           # ln prod (1 - 2/p), 5 <= p <= x
        self.cT = np.cumsum(np.log(pf))                    # theta(x) - ln 6
        self.c1 = np.cumsum(np.log1p(-1.0 / pf))           # ln prod (1 - 1/p), 5 <= p <= x
        self.lnT9 = float(np.sum(np.log1p(-1.0 / (pf - 1) ** 2)))
        del pf

    def i(self, x):
        return int(np.searchsorted(self.pr, int(x), side="right"))

    def lnd2(self, x):                                     # exact, x <= 10^9
        k = self.i(x)
        return float(self.c2[k - 1]) if k else 0.0

    def lnd1(self, x):
        k = self.i(x)
        return float(self.c1[k - 1]) if k else 0.0

    def cost(self, y):
        k = self.i(y)
        return float(self.cT[k - 1]) if k else 0.0

    def lnd2_bound(self, lnx, side):
        """ln prod_{5<=p<=x} (1 - 2/p) = ln 9 + 2 ln prod_{p<=x}(1 - 1/p) + ln T(x), x > 10^9."""
        e = 0.5 / lnx ** 2
        lp = -EG - math.log(lnx) + (math.log1p(e) if side == "hi" else math.log1p(-e))
        lT = self.lnT9 if side == "hi" else self.lnT9 + math.log1p(-1.0 / (1e9 - 2))
        return math.log(9.0) + 2 * lp + lT

    def lnd1_bound(self, lnx, side):                       # one tooth, all primes, x > 10^9
        e = 0.5 / lnx ** 2
        return -EG - math.log(lnx) + (math.log1p(e) if side == "hi" else math.log1p(-e))


def twin_table_lengths():
    g = set(np.unique(np.geomspace(1e5, NMAX, 160).astype(np.int64)).tolist())
    g |= set(np.unique(np.geomspace(1e5, NMAX // 2, 160).astype(np.int64)).tolist())
    qs = primes_small(21_000)
    scan = [p for p in qs if p >= 3_000][::25] + TWIN_Q + [7_001]
    for q in scan:
        W = W2(q)
        g.add(W)
        Lc = W if W % 2 else W - 1
        g.add((Lc - 1) // 2)
    return np.array(sorted(x for x in g if 1 <= x <= NMAX), dtype=np.int64), sorted(set(scan))


def part_tw(cache):
    pr = np.load(os.path.join(cache, "s54_primes.npy")).astype(np.int64)
    ys = pr[(pr >= 5) & (pr <= YMAX)]
    print(f"== TW: two teeth, least row (5..{YMAX:,}) of (6n-1)(6n+1) for n <= {NMAX:,}; {len(ys):,} rows ==")
    arr = np.zeros(NMAX + 1, dtype=np.uint16)
    for j, p in enumerate(ys, start=1):
        p = int(p)
        inv = pow(6, -1, p)
        for r in (inv, p - inv):
            v = arr[r::p]
            v[v == 0] = j
    print(f"  sieve done {stamp()}")
    Ls, scan = twin_table_lengths()
    tab = np.zeros((len(Ls), len(ys) + 1), dtype=np.int64)
    cur = np.zeros(len(ys) + 1, dtype=np.int64)
    prev = 0
    for t, L in enumerate(Ls):
        cur += np.bincount(arr[prev + 1:L + 1], minlength=len(ys) + 1)
        tab[t] = cur
        prev = int(L)
    del arr
    np.savez(os.path.join(cache, "s57_tw.npz"), Ls=Ls, tab=tab, ys=ys)
    print(f"  table {tab.shape} saved {stamp()}")


class TwTab:
    def __init__(self, cache):
        f = np.load(os.path.join(cache, "s57_tw.npz"))
        self.Ls, self.tab, self.ys = f["Ls"], f["tab"], f["ys"]
        self.pos = {int(L): t for t, L in enumerate(self.Ls)}

    def C(self, L):
        """C(L, y) for every y of ys (index k: y = ys[k]): n <= L with no row 5..y on 6n -+ 1."""
        row = self.tab[self.pos[int(L)]]
        return L - np.cumsum(row[1:])


def gate_family(T, TT, q, L, centred):
    """For the machine q and the window of L columns (one-sided L, or centred 2h + 1 = L), every y <= q:
    rho and L K(rho d_q, d_q) - cost."""
    ys = TT.ys
    m = ys <= q
    if centred:
        h = (L - 1) // 2
        C = 2 * TT.C(h)[m] + 1
    else:
        C = TT.C(L)[m]
    yy = ys[m]
    lnd = np.array([T.lnd2(int(y)) for y in yy])
    cost = np.array([T.cost(int(y)) for y in yy])
    dq = math.exp(T.lnd2(q))
    rho = C / (L * np.exp(lnd))
    a = rho * dq
    with np.errstate(divide="ignore", invalid="ignore"):
        K = a * np.log(a / dq) + (1 - a) * (np.log1p(-a) - math.log1p(-dq))
    mg = np.where(rho < 1, L * K - cost, -np.inf)
    return yy, C, rho, mg, dq


def part_twgate(cache):
    T = Tw(cache)
    TT = TwTab(cache)
    print("== TW: the owner's runs (two teeth): the class s = 0 mod the rows up to y against GF at L = W ==")
    for q in TWIN_Q:
        W = W2(q)
        dq = math.exp(T.lnd2(q))
        print(f"  machine 5..{q:,}: W = {W:,}, d = {dq:.8f}, ln P = {T.cost(q):,.2f}")
        for centred in (False, True):
            L = W if (not centred or W % 2) else W - 1
            yy, C, rho, mg, _ = gate_family(T, TT, q, L, centred)
            j = int(np.argmax(mg))
            k = int(np.argmin(rho))
            lab = "centred" if centred else "one-sided"
            if mg[j] > 0:
                a = rho[j]
                tilt = a * (1 - dq) / (1 - a * dq)
                print(f"    {lab}, L = {L:,}: best y = {int(yy[j]):,}: C = {int(C[j]):,}, rho = {rho[j]:.5f}, tilt "
                      f"{tilt:.5f}, L K - cost = {mg[j]:+,.2f}; rows y with a positive margin: {int((mg > 0).sum())}; "
                      f"least rho {rho[k]:.5f} at y = {int(yy[k]):,}")
            else:
                print(f"    {lab}, L = {L:,}: not reached (largest L K - cost {mg[j]:,.2f} at y = {int(yy[j]):,}); "
                      f"least rho {rho[k]:.5f} at y = {int(yy[k]):,}")
            if not centred:
                print(f"      every row in phase (y = q): C = {int(C[-1]):,}, rho = {rho[-1]:.4f}")
        for y, cen in ((3_559, True), (7_853, False), (6_053, True), (10_883, False), (8_171, True), (13_267, None)):
            for cc in ((cen,) if cen is not None else (False, True)):
                L = W if (not cc or W % 2) else W - 1
                yy, C, rho, mg, _ = gate_family(T, TT, q, L, cc)
                w = np.flatnonzero(yy == y)
                if len(w):
                    i = int(w[0])
                    print(f"      y = {y:,} ({'centred' if cc else 'one-sided'}): C = {int(C[i]):,}, rho = "
                          f"{rho[i]:.5f}, L K - cost = {mg[i]:+,.2f}")
    print("== TW: the least machine where the family reaches (machines 3,001..21,000, every 25th prime) ==")
    Ls, scan = twin_table_lengths()
    first = None
    for q in scan:
        W = W2(q)
        best = -math.inf
        for cen in (False, True):
            L = W if (not cen or W % 2) else W - 1
            yy, C, rho, mg, _ = gate_family(T, TT, q, L, cen)
            best = max(best, float(mg.max()))
        if best > 0 and first is None:
            first = q
        if q in (7_001,) or (first == q):
            print(f"    machine 5..{q:,}: largest L K - cost {best:+,.2f}")
    print(f"  first machine of the scan with a class above GF at L = W: 5..{first:,} {stamp()}")


def zk_margin(k, cost, C, L, lnd_y, lnd_m_lo, lnd_q_hi, lnd_q_lo, m, kap=1.0):
    """Theorem Z with k classes per row: ln of the lower bound of N(L)/P minus L ln(1 - kap d_q)."""
    lam = (m + 1 - k) / k
    A = C * math.exp(-lnd_y)
    r = math.exp(lnd_m_lo)
    B0 = math.exp(lnd_q_hi)
    Tt = 50.0
    for _ in range(8):
        s = (k * (math.e - 1) * C + Tt) / lam
        x = B0 * math.exp(s) / r
        if x >= 1:
            return -math.inf, x, s
        main = A * r * math.log1p(-x)
        Tt = 2 * abs(main) + 50.0
    s = (k * (math.e - 1) * C + Tt) / lam
    x = B0 * math.exp(s) / r
    if x >= 1:
        return -math.inf, x, s
    main = A * r * math.log1p(-x)
    assert Tt >= abs(main) + 50 - 1e-6
    return -cost + main - L * math.log1p(-kap * math.exp(lnd_q_lo)), x, s


def zk_vec(k, cost, C, L, lnd_y, lnd_m_lo, lnd_q_hi, lnd_q_lo, m, kap=1.0):
    """zk_margin over arrays (cost, C, lnd_y) at one (L, m, q-interval)."""
    lam = (m + 1 - k) / k
    A = C * np.exp(-lnd_y)
    r = math.exp(lnd_m_lo)
    B0 = math.exp(lnd_q_hi)
    Tt = np.full(len(C), 50.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for _ in range(8):
            s = (k * (math.e - 1) * C + Tt) / lam
            x = B0 * np.exp(s) / r
            main = np.where(x < 1, A * r * np.log1p(-np.minimum(x, 0.999999)), -np.inf)
            Tt = 2 * np.abs(np.where(np.isfinite(main), main, 0)) + 50.0
        s = (k * (math.e - 1) * C + Tt) / lam
        x = B0 * np.exp(s) / r
        main = np.where(x < 1, A * r * np.log1p(-np.minimum(x, 0.999999)), -np.inf)
        ok = np.isfinite(main) & (Tt >= np.abs(main) + 50 - 1e-6)
    mg = np.where(ok, -cost + main - L * math.log1p(-kap * math.exp(lnd_q_lo)), -np.inf)
    return mg, x, s


def part_tz(cache):
    T = Tw(cache)
    TT = TwTab(cache)
    print("== TZ: theorem Z2 (rows above m >= 3L through lemma K2) against the twin lemma at lengths below q ==")
    ys = TT.ys
    yidx = np.flatnonzero(ys >= 3_000)[::2]
    lnd_y = np.array([T.lnd2(int(ys[i])) for i in yidx])
    cst = np.array([T.cost(int(ys[i])) for i in yidx])
    W = 0.5
    lnqs = np.arange(40.0, 300.01, 1.0)
    best = {}
    Ls = [int(L) for L in TT.Ls if L >= 50_000_000]
    for cen in (False, True):
        for Lg in Ls:
            if cen and 2 * Lg + 1 > NMAX + 1:
                continue
            Cv = TT.C(Lg)[yidx].astype(np.float64)
            C = 2 * Cv + 1 if cen else Cv
            L = 2 * Lg + 1 if cen else Lg
            for j in (1, 2, 3, 4, 5, 6, 8):
                m = (2 ** j) * 3 * L
                lnm = math.log(m)
                lnd_m_lo = T.lnd2(m) if m <= 1e9 else T.lnd2_bound(lnm, "lo")
                for x in lnqs:
                    if x <= lnm + 0.01:
                        continue
                    hi, lo = T.lnd2_bound(x, "hi"), T.lnd2_bound(x + W, "lo")
                    mg, xx, s = zk_vec(2, cst, C, L, lnd_y, lnd_m_lo, hi, lo, m)
                    tb = int(np.argmax(mg))
                    if x not in best or mg[tb] > best[x][0]:
                        best[x] = (float(mg[tb]), cen, L, int(ys[yidx[tb]]), int(C[tb]), j, float(xx[tb]), float(s[tb]))
    print(f"  ln q grid 40..300 by 1 (each cell: every machine with ln q in [x, x + {W}]); y every 2nd row 3,000..10^5;")
    print("  L the table grid >= 5 * 10^7, both windows; m = 2^j 3L, j = 1..6, 8")
    pos = [x for x in lnqs if x in best and best[x][0] > 0]
    for x in lnqs[::10]:
        if x in best:
            b = best[x]
            print(f"    ln q {x:.0f}: largest margin {b[0]:,.1f} (L = {b[2]:,}, y = {b[3]:,}, j = {b[5]})")
    if pos:
        print(f"  proved instances at {len(pos)} cells, ln q from {pos[0]:.0f} to {pos[-1]:.0f}")
        for x in sorted(set([pos[0], pos[-1], max(pos, key=lambda z: best[z][0])])):
            mg, cen, L, y, C, j, xx, s = best[x]
            print(f"    every machine with {x:.1f} <= ln q <= {x + W:.1f}: margin {mg:,.1f} ({'centred' if cen else 'one-sided'}, "
                  f"L = {L:,}, y = {y:,}, C = {C:,}, rho = {C / (L * math.exp(T.lnd2(y))):.5f}, m = 2^{j} 3L, "
                  f"x = {xx:.4f}, s = {s:.2e})")
    else:
        print("  no proved instance on this grid")
    np.save(os.path.join(cache, "s57_tz.npy"), np.array([[x] + [float(v) for v in best[x]] for x in sorted(best)]))
    print(f"  {stamp()}")


TB_CASES = [(1_000_003, 251, 5_270_462), (9_999_991, 631, 166_666_666)]


def part_tb(cache):
    T = Tw(cache)
    pr = np.load(os.path.join(cache, "s54_primes.npy")).astype(np.int64)
    print("== TB: band classes in two teeth (machine q = y2): exact counts, the identity, the cut-share forms ==")
    for q, y1, L in TB_CASES:
        arr = np.ones(L + 1, dtype=bool)
        arr[0] = False
        band = pr[(pr > y1) & (pr <= q)]
        for p in band:
            p = int(p)
            inv = pow(6, -1, p)
            arr[inv::p] = False
            arr[p - inv::p] = False
        C = int(np.count_nonzero(arr))
        del arr
        # the identity: each of 6n -+ 1 is a y1-smooth number times 1 or one prime above y2
        n = np.arange(1, L + 1, dtype=np.int64)
        vm = (6 * n - 1).astype(np.uint32)
        vp = (6 * n + 1).astype(np.uint32)
        del n
        top = 6 * L + 1
        for p in pr[(pr >= 5) & (pr <= y1)]:
            p = int(p)
            pk = p
            while pk <= top:
                inv = pow(6, -1, pk)
                for v, r in ((vm, inv), (vp, (pk - inv) % pk)):
                    s = r - 1                                  # index of n = r
                    if s < 0:
                        s += pk
                    w = v[s::pk]
                    np.floor_divide(w, p, out=w)
                pk *= p
        def ok(v):
            one = v == 1
            big = v > q
            isp = np.zeros(len(v), dtype=bool)
            ib = np.flatnonzero(big)
            vv = v[ib].astype(np.int64)
            k = np.searchsorted(pr, vv)
            isp[ib] = (k < len(pr)) & (pr[np.minimum(k, len(pr) - 1)] == vv)
            return one, isp
        om, tm = ok(vm)
        op, tp = ok(vp)
        del vm, vp
        n11 = int(np.count_nonzero(om & op))
        n1t = int(np.count_nonzero(om & tp))
        nt1 = int(np.count_nonzero(tm & op))
        ntt = int(np.count_nonzero(tm & tp))
        Cid = n11 + n1t + nt1 + ntt
        lnd1, lnd2 = T.lnd2(y1), T.lnd2(q)
        fair = math.exp(lnd2 - lnd1)
        rho = C / L / fair
        cost = T.cost(q) - T.cost(y1)
        dq = math.exp(lnd2)
        lk = [L * Kb(rho * dq, k * dq) if rho < k else float("nan") for k in (1.0, 0.875)]
        lexp = [L * k * dq * (1 - rho / k + rho / k * math.log(rho / k)) if rho < k else float("nan")
                for k in (1.0, 0.875)]
        print(f"  q = {q:,}, band ({y1:,}, q], L = {L:,} (6L + 1 = {top:,}): band sieve C = {C:,}; identity "
              f"{Cid:,} (smooth-smooth {n11:,}, smooth-prime {n1t:,}, prime-smooth {nt1:,}, prime-prime {ntt:,}); "
              f"difference {Cid - C}")
        print(f"    C/L = {C / L:.5f}, fair share d_y2/d_y1 = {fair:.5f}, rho = {rho:.5f}, cost {cost:,.0f}; "
              f"L K at 1: {lk[0]:,.0f}, at 7/8: {lk[1]:,.0f}; EXP gain at 1: {lexp[0]:,.0f}, at 7/8: {lexp[1]:,.0f}; "
              f"L K / cost at 7/8: {lk[1] / cost:.4f}")
        # the same band in one tooth on the same numbers: m <= 6L + 1 with no band factor, among m prime to 6
        arr = np.ones(top + 1, dtype=bool)
        arr[0] = False
        arr[::2] = False
        arr[::3] = False
        for p in band:
            arr[int(p)::int(p)] = False
        c1 = int(np.count_nonzero(arr))
        del arr
        lnd1o = float(np.sum(np.log1p(-1.0 / pr[(pr >= 5) & (pr <= y1)])))
        lnd2o = float(np.sum(np.log1p(-1.0 / pr[(pr >= 5) & (pr <= q)])))
        rho1 = c1 / (top / 3.0) / math.exp(lnd2o - lnd1o)
        print(f"    one tooth on the same numbers (m <= 6L + 1 prime to 6): {c1:,} with no band factor, rho = "
              f"{rho1:.5f}; rho^2 = {rho1 ** 2:.5f}")
        # theorem Z_B in two teeth against LEM(kappa) at these counts, best machine and m
        bestz = (-math.inf, None)
        for kap in (1.0, 0.875):
            for x in np.arange(20.0, 200.1, 1.0):
                for j in range(0, 12):
                    m = (2 ** j) * 3 * L
                    if math.log(m) >= x or m < q:
                        continue
                    lnm = math.log(m)
                    lnd_m_lo = T.lnd2(m) if m <= 1e9 else T.lnd2_bound(lnm, "lo")
                    lnd_q_hi = T.lnd2_bound(x, "hi") if x > LNX9 else T.lnd2(math.exp(x))
                    lnd_q_lo = T.lnd2_bound(x + 0.5, "lo") if x > LNX9 else T.lnd2(math.exp(x + 0.5))
                    mg, xx, s = zk_margin(2, cost, float(C), L, lnd1 - lnd2 + lnd2, lnd_m_lo, lnd_q_hi, lnd_q_lo, m, kap)
                    if mg > bestz[0]:
                        bestz = (mg, (kap, x, j))
        print(f"    Z_B in two teeth: largest margin against LEM over ln q 20..200, m = 2^j 3L: {bestz[0]:,.0f} "
              f"at (kappa, ln q, j) = {bestz[1]}")
    print(f"  {stamp()}")


LNX9 = math.log(1e9)


def part_tc(cache):
    T = Tw(cache)
    print("== TC: the rows 5, 7 (machine 5..7): every class R against GF(1), L <= 105 ==")
    rows = [5, 7]
    d = (3 / 5) * (5 / 7)
    worst = -math.inf
    for R in ([5], [7], [5, 7]):
        dR = math.prod(1 - 2 / p for p in R)
        for L in range(1, 106):
            C = sum(1 for n in range(1, L + 1) if all((6 * n - 1) % p and (6 * n + 1) % p for p in R))
            rho = C / (L * dR)
            if rho < 1 and C > 0:
                mg = L * Kb(rho * d, d) - sum(math.log(p) for p in R)
                worst = max(worst, mg)
    print(f"  largest L K - cost over the classes and L <= 105: {worst:.4f} (GF PROVED at every L for the rows 5, 7: "
          f"{'consistent' if worst < 0 else 'INCONSISTENT'})")
    print("== TC: lemma K2, the conditional step by enumeration: rows 31, 37, 41, 43 (all >= 3L + 1, L = 10), "
          "V = {1, 4, 7, 10} ==")
    U = [31, 37, 41, 43]
    V = [1, 4, 7, 10]
    ph = np.stack([g.ravel() for g in np.meshgrid(*[np.arange(p) for p in U], indexing="ij")], axis=1)
    hit = np.stack([np.stack([((6 * (ph[:, j] + c) - 1) % p == 0) | ((6 * (ph[:, j] + c) + 1) % p == 0)
                              for c in V], axis=1) for j, p in enumerate(U)], axis=1)      # tuples x rows x cols
    shared = int((hit.sum(axis=2) > 1).sum())
    cells = diff = above = 0
    for i in range(len(V)):
        alive = np.all(np.any(hit[:, :, :i], axis=1), axis=1) if i else np.ones(len(ph), dtype=bool)
        if not alive.any():
            break
        Rk = np.any(hit[alive][:, :, :i], axis=2) if i else np.zeros((int(alive.sum()), len(U)), dtype=bool)
        missed = ~np.any(hit[alive][:, :, i], axis=1)
        keys, inv = np.unique(Rk, axis=0, return_inverse=True)
        inv = inv.ravel()
        for g in range(len(keys)):
            sel = inv == g
            got = missed[sel].mean()
            pred = math.prod(1 - 2 / (p - 2 * i) for j, p in enumerate(U) if not keys[g][j])
            S = sum(-math.log1p(-2 / p) for j, p in enumerate(U) if keys[g][j])
            delta = math.prod(1 - 2 / p for p in U)
            cells += 1
            diff += abs(got - pred) > 1e-12
            above += pred > delta * math.exp(S) + 1e-15
    print(f"  {len(ph):,} phase tuples; phases on two columns of V: {shared}; (column, history) cells {cells}: "
          f"formula prod over rows outside R of (1 - 2/(p - 2(i-1))): {diff} differences; above delta e^S: {above}")
    print("== TC: one tooth, ln q = 340, L = 1,000,000,001 through zk_margin with k = 1 ==")
    pr = np.load(os.path.join(cache, "s54_primes.npy")).astype(np.int64)
    pl = pr[pr <= 12_983].astype(np.float64)
    lnd_y = float(np.sum(np.log1p(-1 / pl)))
    th = float(np.sum(np.log(pl)))
    m = 64e9
    for x in (339.0, 340.0, 341.0):
        mg, xx, s = zk_margin(1, th, 54_862_052.0, 1_000_000_001, lnd_y, T.lnd1_bound(math.log(m), "lo"),
                              T.lnd1_bound(x, "hi"), T.lnd1_bound(x, "lo"), m)
        print(f"  ln q = {x}: margin {mg:,.1f} (x = {xx:.5f}, s = {s:.6f})")
    print("== TC: the twin instance at ln q 59..97.5 by steps of 0.5 (centred, L = 10^9 + 1, y = 28,109, m = 2^3 3L "
          "and 2^4 3L) ==")
    TT = TwTab(cache)
    ys = TT.ys
    k = int(np.flatnonzero(ys == 28_109)[0])
    h = 500_000_000
    C = 2 * float(TT.C(h)[k]) + 1
    L = 2 * h + 1
    lnd_y = T.lnd2(28_109)
    cst = T.cost(28_109)
    bad = []
    least = math.inf
    for x in np.arange(55.0, 110.01, 0.5):
        b = -math.inf
        for j in (2, 3, 4, 5):
            m = 2 ** j * 3 * L
            mg, xx, s = zk_margin(2, cst, C, L, lnd_y, T.lnd2_bound(math.log(m), "lo"), T.lnd2_bound(x, "hi"),
                                  T.lnd2_bound(x + 0.5, "lo"), m)
            b = max(b, mg)
        if b > 0:
            least = min(least, b)
        else:
            bad.append(float(x))
    good = [float(x) for x in np.arange(55.0, 110.01, 0.5) if float(x) not in bad]
    print(f"  C = {int(C):,}, rho = {C / (L * math.exp(lnd_y)):.5f}, cost {cst:,.2f}; intervals [x, x + 0.5] proved: "
          f"x from {min(good)} to {max(good)}, gaps {[x for x in bad if min(good) < x < max(good)]}; least margin "
          f"{least:,.1f}")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    part = sys.argv[1].upper()
    cache = sys.argv[2]
    if part == "DEF":
        part_def(cache, int(sys.argv[3]))
    elif part == "RUNS":
        part_runs(cache, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        {"TW": part_tw, "TWG": part_twgate, "TZ": part_tz, "TB": part_tb, "TC": part_tc}[part](cache)
