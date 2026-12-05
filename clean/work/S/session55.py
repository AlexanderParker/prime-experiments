"""Session 55, line S, one tooth: the cut share kappa.

Parts (run from work/S; <cache> = scratch directory):
  TAB  <cache>   least prime factors of n <= 10^9 (primes to 31,623) counted on a grid of lengths
  A    <cache>   checks A1, A3, A4
  R    <cache>   proposition R: rho > 7/8 on L1(y) <= L <= y^2
  G    <cache>   the grid: least rho, the largest kappa no class exceeds, T2, the chain with a cut share
  T1   <cache>   the gate on the chain at the lengths q/100 .. L*(q)
  B3   <cache>   DK and NC at a tilt with a cut share on the enumerated machines
  B4   <cache>   the row step with a cut share: the gate on E SH, the products of kappa'/kappa
  K    <cache>   explicit instances for every kappa above e^gamma / 2
"""
import math
import os
import sys
import time
from decimal import Decimal, getcontext

import numpy as np

import session52 as s52
import session53 as s53
import session54 as s54

getcontext().prec = 60
T0 = time.time()
EG = 0.5772156649015329
NMAX = 1_000_000_000
TOPS = [101, 1_009, 10_007, 100_003, 1_000_003, 10_000_019]


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def Kb(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def Iexp(t):
    return 1 - t + t * np.log(t)


# ---------------------------------------------------------------- the table
def lengths_grid(PS):
    g = set(np.unique(np.geomspace(2, NMAX, 2500).astype(np.int64)).tolist())
    for q in TOPS:
        Ls, Lst = t1_lengths(PS, q)
        for L in Ls:
            g.add(int(L))
            g.add(int((L - 1) // 2))
    g.add(416_641_667)
    g.add(500_000_000)
    return np.array(sorted(x for x in g if 1 <= x <= NMAX), dtype=np.int64)


def dq_theta(PS, q):
    pl = PS.upto(q).astype(np.float64)
    return math.exp(math.fsum(np.log1p(-1.0 / pl))), math.fsum(np.log(pl))


def t1_lengths(PS, q):
    d, th = dq_theta(PS, q)
    Lst = int(th / -math.log1p(-d)) + 1
    Ls = np.unique(np.concatenate((np.geomspace(max(2, q // 100), Lst, 60).astype(np.int64), [q, Lst])))
    return Ls, Lst


def part_tab(cache):
    PS = s54.Primes(cache)
    G = lengths_grid(PS)
    small = PS.upto(math.isqrt(NMAX)).astype(np.int64)            # 3,401 primes
    K = len(small) + 1
    lpf = np.zeros(NMAX + 1, dtype=np.uint16)
    for j in range(len(small) - 1, -1, -1):
        lpf[int(small[j])::int(small[j])] = j + 1
    print(f"least prime factors to {NMAX:,} {stamp()}")
    H = np.zeros((len(G), K), dtype=np.int64)
    acc = np.zeros(K, dtype=np.int64)
    a = 1
    for i, L in enumerate(G):
        L = int(L)
        if L >= a:
            acc += np.bincount(lpf[a:L + 1], minlength=K)
            a = L + 1
        H[i] = acc
    del lpf
    np.savez(os.path.join(cache, "s55_tab.npz"), G=G, H=H)
    print(f"table: {len(G)} lengths x {K} bins {stamp()}")


class Tab:
    """Phi(L, y) for L on the grid, any prime y."""

    def __init__(self, cache, PS):
        f = np.load(os.path.join(cache, "s55_tab.npz"))
        self.G, H = f["G"], f["H"]
        self.S = np.cumsum(H[:, 1:], axis=1)                       # n <= L with lpf index <= j
        self.PS = PS
        self.nsmall = self.S.shape[1]
        self.pos = {int(L): i for i, L in enumerate(self.G)}
        pr = PS.pr.astype(np.float64)
        self.cumlogd = np.cumsum(np.log1p(-1.0 / pr))
        self.cumth = np.cumsum(np.log(pr))

    def phi(self, Li, ys):
        """Phi(G[Li], y) for an array of primes ys (Li an array of grid indices, broadcast)."""
        Li = np.asarray(Li)
        ys = np.asarray(ys, dtype=np.int64)
        iy = self.PS.pi(ys).astype(np.int64)                       # pi(y)
        L = self.G[Li]
        out = np.empty(np.broadcast(Li, ys).shape, dtype=np.int64)
        Lb, iyb, yb = np.broadcast_arrays(L, iy, ys)
        Lib = np.broadcast_to(Li, out.shape)
        sm = iyb <= self.nsmall
        out[sm] = Lb[sm] - self.S[Lib[sm], iyb[sm] - 1]
        bg = ~sm
        piL = self.PS.pi(Lb[bg]).astype(np.int64)
        out[bg] = np.maximum(1, 1 + piL - iyb[bg])
        out[(Lb <= yb)] = 1
        return out

    def dlog(self, ys):
        return self.cumlogd[self.PS.pi(np.asarray(ys)) - 1]

    def theta(self, ys):
        return self.cumth[self.PS.pi(np.asarray(ys)) - 1]


def gates(T):
    i = T.pos[416_641_667]
    j = T.pos[500_000_000]
    v1 = int(T.phi(i, 20_411))
    v2 = 2 * int(T.phi(j, 12_983))
    rho = T.phi(i, 13_751) / (416_641_667 * math.exp(T.dlog(13_751)))
    print(f"gates: Phi(W, 20,411) = {v1:,} (22,173,284); 2 Phi(5e8, 12,983) = {v2:,} (54,862,052); "
          f"rho(W, 13,751) = {float(rho):.6f} (0.925377)")
    assert v1 == 22_173_284 and v2 == 54_862_052


# ---------------------------------------------------------------- A
def z_log(th, C, L, dy, dm, m, dq, T=None):
    """ln of the bound of Z (tail subtracted: tail <= half the main term, so minus ln 2)."""
    main0 = C * (dm / dy) * np.log1p(-dq / dm)
    if T is None:
        T = 3.0 * np.abs(main0) + 100.0
    s = ((math.e - 1) * C + T) / m
    x = dq / dm * np.exp(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        main = C * (dm / dy) * np.log1p(-x)
    ok = (x < 1) & (main > -T + 1.0)
    return np.where(ok, -th + main - math.log(2), -np.inf)


def part_a(cache):
    PS = s54.Primes(cache)
    print("== A1: the instance of Z against a cut share, 60 digits ==")
    y, h = 12_983, 500_000_000
    pl = PS.upto(y)
    C = 2 * int(s54.phi_all(h, pl)[-1])
    L = 2 * h + 1
    dy, th = s54.dec_d(pl), s54.dec_theta(pl)
    eg = Decimal("0.577215664901532860606512090082402431042159335939923598805767")
    m = 64 * 2 * h
    lnm = Decimal(m).ln()
    dm = (-eg).exp() / lnm * (1 - 1 / (2 * lnm * lnm))
    s = ((Decimal(1).exp() - 1) * C + Decimal(4_000_000)) / m
    lq = Decimal(340)
    for sign, name in ((-1, "lower"), (1, "upper"), (0, "central")):
        dq = (-eg).exp() / lq * (1 + sign / (2 * lq * lq))
        zl = -th + C * (dm / dy) * (1 - dq / dm * s.exp()).ln()
        base = zl - L * (1 - dq).ln()
        row = []
        for kap in ("0.98", "0.97", "0.95", "0.9"):
            k = Decimal(kap)
            diff = L * ((1 - k * dq).ln() - (1 - dq).ln())
            row.append(f"kappa {kap}: {base - diff:+,.1f} (difference {diff:,.1f}; owner's base 45,888 gives "
                       f"{45_888 - diff:+,.0f})")
        print(f"  d_q at its {name} bound: margin at kappa = 1 {base:,.1f}; " + "; ".join(row))
    print("== A3: the room at L >= q on the small machines ==")
    for n in (5, 6, 7, 8, 9):
        rows = s54.ROWS[:n]
        P, h1, _ = s54.walk(rows, cache)
        A = math.prod(p - 1 for p in rows)
        d = A / P
        N = s54.N_list(h1)
        q = rows[-1]
        Lst = int(math.log(P) / -math.log1p(-d)) + 1
        room = lambda L: math.log(P) + L * math.log1p(-d) - math.log(N[L])
        Lg = {11: 12, 13: 21, 17: 25, 19: 32, 23: 39}[rows[-1]]
        hz = [((N[L] - N[L + 1]) / N[L] / d, L) for L in range(q, len(N) - 1)]
        print(f"  2..{q}: room at L = q {room(q):.3f}, at L = {Lg} {room(Lg):.3f}; "
              f"least h/d on L >= q {min(hz)[0]:.4f} at L = {min(hz)[1]}; largest gap {len(N) - 1}; L* = {Lst}")
    print("== A4 ==")
    d, th = dq_theta(PS, 49_999)
    W = s54.W_of(49_999)
    Lst = int(th / -math.log1p(-d)) + 1
    print(f"  q = 49,999: W / L* = {W / Lst:.2f}; ln P / (W d) = {th / (W * d):.5f}; exactly: kappa above "
          f"{th / (-W * math.log1p(-d)):.5f} in P (1 - kappa d)^W < 1 to first order")


# ---------------------------------------------------------------- R
def part_r(cache):
    PS = s54.Primes(cache)
    print("== R: rho > 7/8 on L1(y) <= L <= y^2, both windows ==")
    kap = 7 / 8
    eg = math.exp(EG)

    def bound(y):
        """Lower bound of rho over the two windows on the range, and the bound kappa_+ for Z."""
        ly = math.log(y)
        eps = 1 / (2 * ly * ly)
        dup = math.exp(-EG) / ly * (1 + eps)
        thlo = y * (1 - 1 / ly)
        L1lb = thlo * (1 - dup) * eg * ly / (1 + eps)

        def g(L):
            lL = math.log(L)
            return eg / (1 + eps) * (ly / lL) * (1 + 1 / (2 * lL)) - eg / (1 - eps) * (y / L) * (1 + 3 / (2 * ly))

        one = min(g(L1lb), g(y * y))
        hlo = (L1lb - 1) / 2
        cen = min(g(hlo), g(y * y)) * (2 * hlo / (2 * hlo + 1))
        lm = math.log(L1lb - 1)                          # q > m >= L - 1 >= L1 - 1: d_q < d_(L1 - 1)
        D = math.exp(-EG) / lm * (1 + 1 / (2 * lm * lm))
        kplus = kap / ((1 - kap * D) * (1 + D / 2))
        return min(one, cen), kplus

    y0 = None
    for y in PS.upto(10_000):
        y = int(y)
        if y < 285:
            continue
        b, kp = bound(y)
        if b > kp and y0 is None:
            y0 = y
        if b <= kp:
            y0 = None
    worst = min((bound(10 ** e)[0] - bound(10 ** e)[1], e) for e in np.arange(4.0, 30.01, 0.05))
    print(f"  the bound exceeds kappa_+ = 7/8 / ((1 - 7/8 D)(1 + D/2)) at every prime from y0 = {y0:,} to 10,000; on the grid "
          f"y = 10^4 .. 10^30 least excess {worst[0]:.4f} at y = 10^{worst[1]:.2f}; limit e^gamma / 2 = {eg / 2:.4f}")
    for y in (y0, 1_009, 10_007, 10 ** 6, 10 ** 9, 10 ** 15, 10 ** 30):
        b, kp = bound(y)
        print(f"    y = {y:.4g}: lower bound of rho {b:.5f}, kappa_+ {kp:.5f}")
    # the primes below y0 by exact count, every L of the range
    cld = np.cumsum(np.log1p(-1.0 / PS.pr[:1_000_000].astype(np.float64)))
    bad = 0
    least = (-np.inf, None)
    for y in PS.upto(y0 - 1):
        y = int(y)
        pl = PS.upto(y).astype(np.float64)
        dy = math.exp(np.log1p(-1 / pl).sum())
        th = float(np.log(pl).sum())
        L1 = th / -math.log1p(-dy)
        Ls = np.arange(max(y + 1, math.ceil(L1)), y * y + 1, dtype=np.int64)
        if len(Ls) == 0:
            continue
        piy = int(PS.pi(y))
        ro = (1 + PS.pi(Ls).astype(np.int64) - piy) / (Ls * dy)
        hs = np.arange(max(1, math.ceil((L1 - 1) / 2)), y * y + 1, dtype=np.int64)
        rc = 2 * np.maximum(1, 1 + PS.pi(hs).astype(np.int64) - piy) / ((2 * hs + 1) * dy)
        for arr, Lv in ((ro, Ls), (rc, 2 * hs + 1)):
            Lf = Lv.astype(np.float64)
            gf = np.where(arr < kap, Lf * Kb(arr * dy, kap * dy) - th, -np.inf)
            Dm = np.exp(cld[PS.pi(Lv - 1) - 1])                    # q > m >= L - 1: d_q < d_(L-1)
            zn = np.full(len(Lv), -np.inf)
            for f in np.geomspace(1e-4, 1.0, 60):
                D = f * Dm
                zn = np.maximum(zn, Lf * D * (kap / (1 - kap * D) - arr * (1 + D / 2)) - th)
            bad += int((gf > 0).sum() + (zn > 0).sum())
            v = max(float(gf.max()), float(zn.max()))
            if v > least[0]:
                j = int(np.argmax(np.maximum(gf, zn)))
                least = (v, (y, int(Lv[j]), float(arr[j])))
    print(f"  primes y < {y0:,}, every L in [L1(y), y^2], both windows: cells where a class exceeds GF(7/8) or the "
          f"necessary condition of Z for LEM(7/8) holds: {bad}; largest excess {least[0]:.3f} at (y, L, rho) = {least[1]} {stamp()}")


# ---------------------------------------------------------------- G: the grid
def ygrid(PS):
    a = PS.upto(1_000_000)
    pr = PS.pr
    big = np.unique(pr[np.searchsorted(pr, np.geomspace(1_000_003, NMAX * 0.999, 400).astype(np.int64))])
    return np.concatenate((a, big.astype(np.int64)))


def solve_kappa(f, lo, hi, n=50):
    """The least kappa in [lo, hi] with f(kappa) > 0 (f increasing); hi where none."""
    for _ in range(n):
        mid = (lo + hi) / 2
        pos = f(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return hi


def part_g(cache):
    PS = s54.Primes(cache)
    T = Tab(cache, PS)
    gates(T)
    ys = ygrid(PS)
    G = T.G
    nG = len(G)
    print(f"== G: {nG} lengths, {len(ys):,} primes y ==")
    KCAP = 1.2
    res = {}
    lnq_grid = np.arange(20.0, 800.01, 10.0)
    Kmult = (2.0, 8.0, 32.0, 128.0)
    chunk = 4000
    least_rho = (9.0, None)
    least_rho_all = (9.0, None)
    extra = {"u2": (9.0, None), "y293": (9.0, None)}
    kap = {"GF": (9.0, None), "EXP": (9.0, None), "LEM": (9.0, None)}
    brk = {"GF": 0, "EXP": 0, "LEM": 0}
    near = {"GF": (np.inf, None), "LEM": (np.inf, None)}
    chain_least = (9.0, None)
    for c0 in range(0, len(ys), chunk):
        yc = ys[c0:c0 + chunk]
        ldy = T.dlog(yc)
        dy = np.exp(ldy)
        th = T.theta(yc)
        Phi = T.phi(np.arange(nG)[:, None], yc[None, :]).astype(np.float64)
        for win in ("one", "cen"):
            if win == "one":
                Lw = G.astype(np.float64)[:, None] * np.ones_like(dy)[None, :]
                C = Phi.copy()
                if c0 == 0:
                    C[:, 0] = np.floor(G / 2)                       # y = 2: the class with fewer columns
            else:
                Lw = (2 * G + 1).astype(np.float64)[:, None] * np.ones_like(dy)[None, :]
                C = 2 * Phi
            valid = Lw > yc[None, :]
            rho = C / (Lw * dy[None, :])
            L1 = th / -np.log1p(-dy)
            rel = valid & (Lw >= L1[None, :])
            Lsq = (G if win == "one" else G).astype(np.float64)[:, None]
            beyond = rel & (Lsq > (yc.astype(np.float64) ** 2)[None, :])
            big = rel & (yc[None, :] >= 293)
            for mask, name in ((valid, "all"), (rel, "rel"), (beyond, "u2"), (big, "y293")):
                r2 = np.where(mask, rho, np.inf)
                k = np.unravel_index(int(np.argmin(r2)), r2.shape)
                v = (float(r2[k]), (win, int(yc[k[1]]), int(Lw[k]), float(C[k])))
                if name == "rel" and v[0] < least_rho[0]:
                    least_rho = v
                if name == "all" and v[0] < least_rho_all[0]:
                    least_rho_all = v
                if name in ("u2", "y293") and v[0] < extra[name][0]:
                    extra[name] = v
            # GF and EXP on the machine q = y (the worst q), tilt in [0, 1]
            dd = dy[None, :]
            th2 = th[None, :]
            for name in ("GF", "EXP"):
                if name == "GF":
                    F = lambda kk, rr=rho, LL=Lw: LL * Kb(rr * dd, np.minimum(kk, 0.999 / dd) * dd) - th2
                else:
                    F = lambda kk, rr=rho, LL=Lw: LL * dd * kk * Iexp(rr / kk) - th2
                cand = rel & (rho < KCAP) & (F(KCAP) > 0)
                if not cand.any():
                    continue
                idx = np.nonzero(cand)
                rr, LL, dsub, tsub = rho[idx], Lw[idx], dy[idx[1]], th[idx[1]]
                if name == "GF":
                    f = lambda kk: LL * Kb(rr * dsub, kk * dsub) - tsub
                else:
                    f = lambda kk: LL * dsub * kk * Iexp(rr / kk) - tsub
                ks = solve_kappa(f, rr, np.full_like(rr, KCAP))
                j = int(np.argmin(ks))
                if ks[j] < kap[name][0]:
                    kap[name] = (float(ks[j]), (win, int(yc[idx[1][j]]), int(LL[j]), float(rr[j])))
                brk[name] += int(((f(np.full_like(rr, 7 / 8)) > 0) & (rr < 7 / 8)).sum())
                if name == "GF":
                    mg = -f(np.full_like(rr, 7 / 8))
                    sel = rr < 7 / 8
                    if sel.any():
                        jj = int(np.argmin(np.where(sel, mg, np.inf)))
                        if mg[jj] < near["GF"][0]:
                            near["GF"] = (float(mg[jj]), (win, int(yc[idx[1][jj]]), int(LL[jj]), float(rr[jj])))
            # LEM through Z: rows above m >= L - 1 strike one column each; q above m
            cz = rel & (rho < 1.0) & (Lw >= 1e4) & (yc[None, :] <= 200_000)
            if cz.any():
                idx = np.nonzero(cz)
                rr, LL, CC = rho[idx], Lw[idx], C[idx]
                dsub, tsub = dy[idx[1]], th[idx[1]]
                best = np.full(len(rr), 9.0)
                bestm = np.full(len(rr), -np.inf)
                for Km in Kmult:
                    m = Km * (LL - 1)
                    lnm = np.log(m)
                    exact = m <= NMAX
                    dm_ex = np.exp(T.cumlogd[np.minimum(PS.pi(np.minimum(m, NMAX).astype(np.int64)), len(PS.pr)) - 1])
                    dm = np.where(exact, dm_ex, s54.mertens_low(lnm) if False else np.exp(-EG) / lnm * (1 - 1 / (2 * lnm ** 2)))
                    for lq in lnq_grid:
                        dq = math.exp(-EG) / lq
                        ok = lnm < lq
                        if not ok.any():
                            continue
                        zl = z_log(tsub, CC, LL, dsub, dm, m, dq)
                        zl = np.where(ok, zl, -np.inf)
                        with np.errstate(over="ignore", invalid="ignore"):
                            ks = (1 - np.exp(zl / LL)) / dq
                        mg78 = zl - LL * math.log1p(-7 / 8 * dq)
                        best = np.minimum(best, np.where(np.isfinite(zl), ks, 9.0))
                        bestm = np.maximum(bestm, mg78)
                j = int(np.argmin(best))
                if best[j] < kap["LEM"][0]:
                    kap["LEM"] = (float(best[j]), (win, int(yc[idx[1][j]]), int(LL[j]), float(rr[j])))
                brk["LEM"] += int((bestm > 0).sum())
                jj = int(np.argmax(bestm))
                if -bestm[jj] < near["LEM"][0]:
                    near["LEM"] = (float(-bestm[jj]), (win, int(yc[idx[1][jj]]), int(LL[jj]), float(rr[jj])))
            # the chain with a cut share: cell (r = y, tilt 1 - kappa d_q / d_y, bound (1 - kappa d_q)^L); x = kappa d_q
            cc = rel & (rho < 1.0) & (Lw >= 1e4) & (yc[None, :] <= 200_000)
            if cc.any():
                idx = np.nonzero(cc)
                rr, LL, CC = rho[idx], Lw[idx], C[idx]
                dsub, tsub = dy[idx[1]], th[idx[1]]
                kmin = np.full(len(rr), 9.0)
                for t in np.geomspace(1e-3, 0.95, 120):
                    x = t * dsub
                    mg = tsub - CC * np.log1p(-x / dsub) + LL * np.log1p(-x)
                    kmin = np.where((mg < 0) & (kmin > 8), t, kmin)        # kappa = x / d_q, d_q < d_y: kappa > t
                j = int(np.argmin(kmin))
                if kmin[j] < chain_least[0]:
                    chain_least = (float(kmin[j]), (win, int(yc[idx[1][j]]), int(LL[j]), float(rr[j])))
        print(f"  y to {int(yc[-1]):,} {stamp()}")
    print(f"  least rho over every class (L > y): {least_rho_all[0]:.6f} at (window, y, L, C) = {least_rho_all[1]}")
    print(f"  least rho over the classes with L >= L1(y): {least_rho[0]:.6f} at (window, y, L, C) = {least_rho[1]}")
    print(f"  least rho over the classes with L >= L1(y) and y >= 293: {extra['y293'][0]:.6f} at {extra['y293'][1]}")
    print(f"  least rho over the classes beyond y^2 (L > y^2, resp. h > y^2): {extra['u2'][0]:.6f} at {extra['u2'][1]}")
    for k, v in kap.items():
        print(f"  largest kappa no class of the grid exceeds, {k}: {v[0]:.5f} (first exceeded at (window, y, L, rho) = {v[1]})")
    print(f"  T2: broken cells at kappa = 7/8: GF {brk['GF']}, EXP {brk['EXP']}, LEM through Z {brk['LEM']}")
    print(f"  T2: least margin against GF(7/8) among the cells with rho < 7/8: {near['GF']}")
    print(f"  T2: least margin against LEM(7/8) through Z (best q, m): {near['LEM']}")
    print(f"  chain with a cut share: least kappa with a broken cell on the grid: about {chain_least[0]:.4f} (d_q just "
          f"below d_y; larger with smaller d_q) at (window, y, L, rho) = {chain_least[1]}")


# ---------------------------------------------------------------- T1
def part_t1(cache):
    PS = s54.Primes(cache)
    T = Tab(cache, PS)
    gates(T)
    print("== T1: the gate on the chain at the lengths q/100 .. L*(q), both windows ==")
    for q in TOPS:
        d, thq = dq_theta(PS, q)
        Ls, Lst = t1_lengths(PS, q)
        ys = PS.upto(q - 1)
        ldy = T.dlog(ys)
        dy = np.exp(ldy)
        th = T.theta(ys)
        r = np.where(ys == 2, 3, ys)
        dr = np.exp(T.dlog(r))
        lz = -np.log1p(-d / dr)
        out = {}
        for win in ("one", "cen"):
            least_hi = (np.inf, None)
            least_lo = (np.inf, None)
            per = np.inf
            broken = 0
            for L in Ls:
                L = int(L)
                if win == "one":
                    i = T.pos[L]
                    C = T.phi(i, ys).astype(np.float64)
                    C[0] = L // 2
                    Lw = L
                else:
                    h = (L - 1) // 2
                    if h < 1:
                        continue
                    i = T.pos[h]
                    C = 2.0 * T.phi(i, ys)
                    Lw = 2 * h + 1
                mg = th + C * (dr / dy) * lz + Lw * math.log1p(-d)
                broken += int((mg < 0).sum())
                j = int(np.argmin(mg))
                cell = (float(mg[j]), (int(r[j]), int(ys[j]), Lw))
                if Lw >= q:
                    if cell[0] < least_hi[0]:
                        least_hi = cell
                elif cell[0] < least_lo[0]:
                    least_lo = cell
                rho = C / (Lw * dy)
                L1 = th / -np.log1p(-dy)
                rr = np.where((Lw >= L1) & (ys >= 3), rho, np.inf)
                k = int(np.argmin(rr))
                if np.isfinite(rr[k]):
                    per = min(per, float(mg[k] / (Lw * d)))
            out[win] = (broken, least_hi, least_lo, per)
        pred = Ls[np.searchsorted(Ls, q)] * d * d * (1 + 2.67 * d) + math.log(2)
        print(f"  q = {q:,}: d_q = {d:.6f}, L* = {Lst:,}, cells {len(Ls) * len(ys) * 2:,}; prediction at L = q about {pred:,.1f}")
        for win, (b, hi, lo, per) in out.items():
            print(f"    {win}: broken {b}; least margin on L >= q {hi[0]:,.2f} at (r, y, L) = {hi[1]}; on L < q "
                  f"{lo[0]:,.2f} at {lo[1]}; least margin / (L d_q) at the row of least rho {per:.4f}")
        print(f"    {stamp()}")


# ---------------------------------------------------------------- B3
def part_b3(cache):
    from fractions import Fraction
    print("== B3: DK and NC at a tilt with the cut share 7/8 (integers) ==")
    for n, Lmax in ((3, 30), (4, 210), (5, 400), (6, 300), (7, 200), (8, 179), (9, 179)):
        rows = s54.ROWS[:n]
        P, A = s53.PA(rows, 1)
        H = s54.Hn(n, cache)
        bad = []
        least = None
        for L in range(1, Lmax + 1):
            c = [int(x) for x in H[L, :L + 1]]
            c1 = [int(x) for x in H[L + 1, :L + 2]]
            C = C1 = Y = 0
            for k in range(L):
                C += c[k]
                C1 += c1[k]
                Y += C - C1
                v = 8 * P * Y - 7 * A * C                           # 8 P^2 D_k(7/8)
                if v < 0:
                    bad.append((L, k))
                if C > 0:
                    rat = Fraction(P * Y, A * C)                    # P(next open | X <= k) / d
                    if least is None or rat < least[0]:
                        least = (rat, L, k)
        print(f"  2..{rows[-1]}, L <= {Lmax}: D_k(7/8) < 0 at {len(bad)} cells {bad[:6]}; least P(next open | X <= k) / d "
              f"= {float(least[0]):.4f} at (L, k) = {least[1:]}")
    for n, Lmax in ((3, 60), (4, 210), (5, 400), (6, 300)):
        rows = s54.ROWS[:n]
        P, A = s53.PA(rows, 1)
        H = s54.Hn(n, cache)
        zden = 20
        zp = [zden ** i for i in range(Lmax + 3)]

        def I(L, j):
            v = 0
            for k in range(L, -1, -1):
                v = v * j + int(H[L, k]) * zp[L - k]
            return v

        ex = []
        prev = [I(1, j) for j in range(21)]
        for L in range(1, Lmax + 1):
            nxt = [I(L + 1, j) for j in range(21)]
            for j in range(21):
                if 8 * P * nxt[j] > (zden * (8 * P - 7 * A) + 7 * A * j) * prev[j]:
                    ex.append((L, j))
            prev = nxt
        print(f"  NC at a tilt with 7/8, 2..{rows[-1]}, L <= {Lmax}, z = j/20, j = 0..20: {len(ex)} exceptions {ex[:6]}")
    print("  OS and SB with a cut share at k = 0: T_0 = L d (kappa - 1 + kappa d) and U_0 = L d (kappa - 1), below 0 for kappa < 1")


# ---------------------------------------------------------------- B4
def kappa_next(kap, dM, r, L, z):
    """kappa' allowed by the bound of B4 (first shared range: mu = 2; any row: mu = ceil(L/(2r)))."""
    mu = math.ceil(L / (2 * r))
    dp = dM * (1 - 1 / r)
    if z >= 1:
        return kap
    eps = min(1 / (L * kap * dM * z), math.log(1 / z))
    v = z * math.exp(eps)
    lc = (2 * math.log(1 - z) + math.log(max(mu - 1, 1)) - math.log(2 * r) - mu * math.log(z) - 1 - math.log(eps)
          + L * (math.log1p(-kap * dM * (1 - v)) - math.log1p(-kap * dp * (1 - z))))
    if mu < 2:
        return kap
    l1c = lc if lc > 40 else math.log1p(math.exp(lc))
    val = 1 - math.exp(l1c / L) * (1 - kap * dp * (1 - z))
    return val / (dp * (1 - z))


def part_b4(cache):
    PS = s54.Primes(cache)
    print("== B4: the gate on the bound of E SH (first shared range, joint counts of session 53) ==")
    for M, r, L0, L1 in (([2, 3, 5], 7, 15, 28), ([2, 3, 5, 7], 11, 23, 44), ([2, 3, 5, 7, 11], 13, 27, 52),
                         ([2, 3, 5, 7, 11, 13], 17, 35, 68), ([2, 3, 5, 7, 11, 13, 17], 19, 39, 76),
                         ([2, 3, 5, 7, 11, 13, 17, 19], 23, 47, 92), ([2, 3, 5, 7, 11, 13, 17, 19, 23], 29, 59, 116)):
        J = s53.joint(M, r, L0, L1, cache)
        P, A = s53.PA(M, 1)
        d = A / P
        cells = bad = 0
        worst = 0.0
        for L in range(L0, L1 + 1):
            if not (2 * r < L <= 4 * r):
                continue
            c, n2 = s53.pair_tables(J, L, r)
            k = np.arange(len(c), dtype=np.float64)
            c = np.array(c, dtype=np.float64)
            n2 = np.array(n2, dtype=np.float64)
            for z in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
                esh = (1 - z) ** 2 / r * (n2 * z ** (k - 2)).sum() / P
                eps = min(1 / (L * d * z), math.log(1 / z))
                emx = (c * (z * math.exp(eps)) ** k).sum() / P
                b1 = (1 - z) ** 2 / (2 * r) * (c * k * z ** (k - 2)).sum() / P
                b2 = (1 - z) ** 2 / (2 * r * z * z * math.e * eps) * emx
                b3 = b2 / emx * (1 - d * (1 - z * math.exp(eps))) ** L
                cells += 1
                bad += not (esh <= b1 * (1 + 1e-12) and b1 <= b2 * (1 + 1e-12) and b2 <= b3 * (1 + 1e-12))
                worst = max(worst, esh / b3)
        print(f"  ({M[-1]}, {r}): {cells} cells (L, z); the chain E SH <= ... <= c (1 - d (1 - z e^eps))^L broken at {bad}; "
              f"largest E SH / bound {worst:.4f}")
    print("== B4: the products of kappa'/kappa ==")
    pr = PS.upto(10_000_000)
    cl = np.cumsum(np.log1p(-1.0 / pr.astype(np.float64)))
    for L in (1_000, 100_000, 10_000_000):
        rows = [int(p) for p in pr if L / 4 < p < L / 2 and p >= 3]
        row = []
        for z in (0.1, 0.5, 0.9, 0.99):
            kap = 7 / 8
            for p in rows:
                dM = math.exp(cl[int(np.searchsorted(pr, p)) - 1])
                kap = kappa_next(kap, dM, p, L, z)
            row.append(f"z = {z}: {kap / (7 / 8):.5f}")
        print(f"  first shared range at L = {L:,}: rows {rows[0]:,}..{rows[-1]:,} ({len(rows)}); product of kappa'/kappa "
              f"from 7/8: " + "; ".join(row))
    q = 49_999
    W = s54.W_of(q)
    print(f"  at L = W({q:,}) = {W:,} the first shared range is the rows {W // 4:,}..{W // 2:,}: none of the rows of the machine")
    print("  every row (m_c <= ceil(L/(2r))), from GF(1) on 2..13 at every L, rows 17, 19, .. at L = W(49,999):")
    for z in (0.5, 0.9, 0.99, 0.999, 0.9999):
        kap = 1.0
        last = None
        for p in pr:
            p = int(p)
            if p <= 13:
                continue
            if p > q:
                break
            dM = math.exp(cl[int(np.searchsorted(pr, p)) - 1])
            k2 = kappa_next(kap, dM, p, W, z)
            if not (k2 > 0):
                last = p
                break
            kap = k2
        print(f"    z = {z}: " + (f"kappa' <= 0 at the row {last:,} (kappa before it {kap:.4f})" if last else
                                  f"kappa at the top {kap:.5f}; kappa (1 - z) = {kap * (1 - z):.2e} against 0.00230"))


# ---------------------------------------------------------------- K: every kappa above e^gamma / 2
def part_k(cache):
    """The machine y at L = y^2 (one-sided aligned class) against GF(kappa) and, through Z, LEM(kappa), from the
    bounds pi(x) < (x / ln x)(1 + 3/(2 ln x)), theta(y) < 1.01624 y and the two bounds of the product of 1 - 1/p.
    Everything per unit length (L = y^2 = e^(2 ln y)), so that ln y can be large."""
    print("== K: explicit instances for kappa above e^gamma / 2 = %.5f ==" % (math.exp(EG) / 2))
    lys = np.arange(5.7, 4000.0, 0.01)

    def pieces(ly):
        lL = 2 * ly
        a = 1 / lL * (1 + 3 / (2 * lL)) + np.exp(-lL)              # C_up / L
        dlo = math.exp(-EG) / ly * (1 - 1 / (2 * ly * ly))
        th_L = 1.01624 * np.exp(-ly)                                  # theta_up / L
        return a, dlo, th_L

    for kap in (0.98, 0.95, 0.93, 0.92, 0.91, 0.90, 0.895, 0.892):
        a, dlo, th_L = pieces(lys)
        b = kap * dlo
        with np.errstate(invalid="ignore", divide="ignore"):
            mg = np.where(a < b, Kb(a, b) - th_L, -np.inf)              # margin of GF per unit length
        pos = mg > 0
        if not pos.any():
            gf = "none to ln y = 4,000"
        else:
            i = int(np.argmax(pos))
            gf = (f"every prime y with ln y >= {lys[i]:.2f} (y about 10^{lys[i] / math.log(10):.1f}; positive at every "
                  f"grid point to ln y = 4,000: {bool(pos[i:].all())})")
        zres = "none to ln y = 4,000"
        for j in range(0, len(lys), 20):
            ly = float(lys[j])
            a1, dlo1, th1 = [float(v) for v in pieces(np.array(ly))]
            rho_up = a1 / dlo1
            lm = 2 * ly                                                   # m = L
            dm = math.exp(-EG) / lm * (1 - 1 / (2 * lm * lm))
            best = -np.inf
            for lam in np.geomspace(lm * 1.5, lm * 400, 200):
                cor = []
                for lq, sgn in ((lam + 1, -1), (lam, 1)):
                    dq = math.exp(-EG) / lq * (1 + sgn / (2 * lq * lq))
                    main0 = rho_up * dm * math.log1p(-dq / dm)
                    s = (math.e - 1) * a1 + 3 * abs(main0) + 100 * math.exp(-lm)
                    x = dq / dm * math.exp(s)
                    if x >= 1:
                        cor.append(-np.inf)
                        continue
                    main = rho_up * dm * math.log1p(-x)
                    cor.append(-th1 + main - math.log(2) * math.exp(-lm) - math.log1p(-kap * dq))
                best = max(best, min(cor))
            if best > 0:
                zres = f"ln y = {ly:.2f} (y about 10^{ly / math.log(10):.1f}; margin per unit length {best:.3g})"
                break
        print(f"  kappa = {kap}: GF(kappa) exceeded by the machine y at L = y^2 for {gf}; LEM(kappa) through Z first at {zres}")


if __name__ == "__main__":
    part = sys.argv[1]
    cache = sys.argv[2]
    {"TAB": part_tab, "A": part_a, "R": part_r, "G": part_g, "T1": part_t1, "B3": part_b3, "B4": part_b4, "K": part_k}[part](cache)
