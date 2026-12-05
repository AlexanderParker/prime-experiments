"""Session 56, line S, one tooth: band classes, the identity of their fixed columns, proved instances.

Band (y1, y2]: the class s = 0 mod every prime of the band; fixed columns = n in 1..L with no band prime as a
factor (C of them); the free rows (p <= y1 and y2 < p <= q) leave each open at the share d_y1 d_q / d_y2.

Parts (run from work/S; <cache> = scratch directory):
  GATE <cache>   the bounds of Rosser and Schoenfeld against the exact values at every prime to 10^9
  CNT1 <cache>   the five counts of A2 by a band sieve
  CNT2 <cache>   the identity C = Psi(L, y1) + sum_s (pi(L/s) - pi(y2)) by a cofactor sieve (Psi) and pi
  A3   <cache>   the leading terms against the exact counts; the owner's thresholds under the owner's model
  INS  <cache>   the two-term bound of C against the five exact counts; the test cases
  B2   <cache>   proved instances against GF(kappa), EXP(kappa) at a free length (machine q = y2)
  B3   <cache>   theorem Z with a band against LEM(kappa) at lengths below q
  B4   <cache>   at L*(q): band classes against GF(kappa), EXP(kappa); the chain cells
  B6   <cache>   the conditional step with shared phases by enumeration; exact covering against independent
"""
import math
import os
import sys
import time
from fractions import Fraction
from itertools import product as iproduct

import numpy as np

T0 = time.time()
EG = 0.5772156649015329
BM = 0.2614972128476428          # the constant of Meissel and Mertens
XMAX = 1.0e9                     # the table holds every prime up to 10^9
LNXMAX = math.log(XMAX)
EGM = math.exp(-EG)


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def Kb(a, b):
    return a * math.log(a / b) + (1 - a) * (math.log1p(-a) - math.log1p(-b))


def Iexp(t):
    return 1 - t + t * math.log(t)


# ---------------------------------------------------------------- the table and the bounds
class Tab:
    """Exact sums over the primes to 10^9; the bounds of Rosser and Schoenfeld above. Arguments are ln x."""

    def __init__(self, cache, light=False):
        self.pr = np.load(os.path.join(cache, "s54_primes.npy")).astype(np.int64)
        if light:
            return
        pf = self.pr.astype(np.float64)
        self.cS = np.cumsum(1.0 / pf)
        self.cT = np.cumsum(np.log(pf))
        self.cD = np.cumsum(np.log1p(-1.0 / pf))
        del pf

    def cnt(self, x):
        xi = np.floor(np.asarray(x, dtype=np.float64) + 1e-7).astype(np.int64)
        return np.searchsorted(self.pr, xi, side="right")

    def _gen(self, lnx, arr, f_lo, f_hi, side, zero):
        lnx = np.atleast_1d(np.asarray(lnx, dtype=np.float64))
        out = np.empty_like(lnx)
        inn = lnx <= LNXMAX
        if inn.any():
            i = self.cnt(np.exp(lnx[inn]))
            out[inn] = np.where(i > 0, arr[np.maximum(i - 1, 0)], zero)
        o = ~inn
        if o.any():
            out[o] = (f_hi if side == "hi" else f_lo)(lnx[o])
        return out

    def S(self, lnx, side):          # sum of 1/p, p <= x
        return self._gen(lnx, self.cS, lambda L: np.log(L) + BM - 0.5 / L ** 2,
                         lambda L: np.log(L) + BM + 0.5 / L ** 2, side, 0.0)

    def lnd(self, lnx, side):        # ln of the product of (1 - 1/p), p <= x
        return self._gen(lnx, self.cD, lambda L: -EG - np.log(L) + np.log1p(-0.5 / L ** 2),
                         lambda L: -EG - np.log(L) + np.log1p(0.5 / L ** 2), side, 0.0)

    def thr(self, lnx, side):        # theta(x) / x
        lnx = np.atleast_1d(np.asarray(lnx, dtype=np.float64))
        v = self._gen(lnx, self.cT, lambda L: 1 - 0.5 / L, lambda L: 1 + 0.5 / L, side, 0.0)
        inn = lnx <= LNXMAX
        v[inn] = v[inn] / np.exp(lnx[inn])
        return v

    def pir(self, lnx, side):        # pi(x) / x
        lnx = np.atleast_1d(np.asarray(lnx, dtype=np.float64))
        out = np.empty_like(lnx)
        inn = lnx <= LNXMAX
        if inn.any():
            out[inn] = self.cnt(np.exp(lnx[inn])) / np.exp(lnx[inn])
        o = ~inn
        L = lnx[o]
        out[o] = (1 / L) * (1 + (1.5 if side == "hi" else 0.5) / L)
        return out


def s1(T, lnx, side):
    return float(T.S(lnx, side)[0])


def frac_up(T, lnL, lny1, lny2, N=2000):
    """Upper bound of C / L for the band (y1, y2] at the length L: two-term inclusion and exclusion
    (Bonferroni), valid at every L; equal up to the floors when 3 ln y1 >= ln L."""
    lny2 = min(lny2, lnL)
    if lny2 <= lny1:
        return 1.0
    S1lo = s1(T, lny2, "lo") - s1(T, lny1, "hi")
    lnb = min(lny2, lnL / 2)
    S2 = 0.0
    if lnb > lny1:
        lt = np.linspace(lny1, lnb, N + 1)
        g = T.S(np.minimum(lny2, lnL - lt[:-1]), "hi") - T.S(lt[:-1], "lo")
        g = np.maximum(g, 0.0)
        g = np.maximum.accumulate(g[::-1])[::-1]
        D = T.S(lt[1:], "hi") - s1(T, lny1, "lo")
        D = np.maximum(D, 0.0)
        S2 = float(g[-1] * D[-1] + np.sum(D[:-1] * (g[:-1] - g[1:])))
    pif = float(T.pir(lny2, "hi")[0]) * math.exp(lny2 - lnL)
    return 1.0 - S1lo + S2 + pif


# ---------------------------------------------------------------- GATE
def part_gate(cache):
    T = Tab(cache)
    pr = T.pr
    print("== GATE: the bounds of Rosser and Schoenfeld at every prime to 10^9 ==")
    i = np.arange(len(pr))
    lp = np.log(pr.astype(np.float64))
    lpn = np.append(lp[1:], math.log(1_000_000_007.0))
    pn = np.append(pr[1:], 1_000_000_007).astype(np.float64)
    p = pr.astype(np.float64)
    res = []
    m = pr >= 286
    res.append(("sum 1/p <= lnln x + B + 1/(2 ln^2 x), x >= 286",
                np.min((np.log(lp) + BM + 0.5 / lp ** 2 - T.cS)[m])))
    res.append(("sum 1/p >= lnln x + B - 1/(2 ln^2 x), x > 1",
                np.min(T.cS - (np.log(lpn) + BM - 0.5 / lpn ** 2))))
    res.append(("theta(x) <= x (1 + 1/(2 ln x))", np.min(p * (1 + 0.5 / lp) - T.cT)))
    m2 = pn > 563
    res.append(("theta(x) >= x (1 - 1/(2 ln x)), x >= 563", np.min((T.cT - pn * (1 - 0.5 / lpn))[m2])))
    res.append(("prod >= e^-g / ln x (1 - 1/(2 ln^2 x)), x >= 285",
                np.min((T.cD - (-EG - np.log(lp) + np.log1p(-np.minimum(0.5 / lp ** 2, 0.999999))))[pr >= 285])))
    m3 = pn >= 285
    res.append(("prod <= e^-g / ln x (1 + 1/(2 ln^2 x)), x >= 285",
                np.min(((-EG - np.log(lpn) + np.log1p(0.5 / lpn ** 2)) - T.cD)[m3])))
    res.append(("pi(x) <= x/ln x (1 + 3/(2 ln x))", np.min(p / lp * (1 + 1.5 / lp) - (i + 1))))
    m4 = pn > 59
    res.append(("pi(x) >= x/ln x (1 + 1/(2 ln x)), x >= 59", np.min(((i + 1) - pn / lpn * (1 + 0.5 / lpn))[m4])))
    for name, v in res:
        print(f"  {name}: least slack {v:.6g}  ({'holds' if v > 0 else 'FAILS'})")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- CNT
CASES = [(1_000_003, 251, 31_622_776), (1_000_003, 997, 100_000_000), (9_999_991, 631, 1_000_000_000),
         (9_999_991, 3_163, 1_000_000_000), (99_991, 47, 1_000_000_000)]
OWNER_C = [7_903_810, 37_641_692, 269_508_225, 359_356_306, 403_902_119]


def part_cnt1(cache):
    T = Tab(cache, light=True)
    pr = T.pr
    print("== CNT1: the fixed columns of the five bands by a band sieve ==")
    out = []
    for (q, y1, L), oc in zip(CASES, OWNER_C):
        arr = np.ones(L + 1, dtype=bool)
        arr[0] = False
        band = pr[(pr > y1) & (pr <= q)]
        for p in band:
            arr[int(p)::int(p)] = False
        C = int(np.count_nonzero(arr))
        del arr
        out.append(C)
        print(f"  q = {q:,}, band ({y1:,}, q], L = {L:,}: C = {C:,} (owner {oc:,}, difference {C - oc}) {stamp()}")
    np.save(os.path.join(cache, "s56_cnt1.npy"), np.array(out, dtype=np.int64))


def part_cnt2(cache):
    T = Tab(cache, light=True)
    pr = T.pr
    print("== CNT2: the identity C = Psi(L, y1) + sum over y1-smooth s <= L/y2 of (pi(L/s) - pi(y2)) ==")
    N = 1_000_000_000
    arr = np.arange(N + 1, dtype=np.uint32)
    checks = sorted(set(c[1] for c in CASES))
    res = {}
    for p in pr[pr <= max(checks)]:
        p = int(p)
        pk = p
        while pk <= N:
            v = arr[pk::pk]
            np.floor_divide(v, p, out=v)
            pk *= p
        if p in checks:
            for k, (q, y1, L) in enumerate(CASES):
                if y1 != p:
                    continue
                psi = int(np.count_nonzero(arr[1:L + 1] == 1))
                M = L // q
                s = np.flatnonzero(arr[1:M + 1] == 1) + 1
                pis = np.searchsorted(pr, L // s, side="right")
                tail = int(np.sum(pis - np.searchsorted(pr, q, side="right")))
                res[k] = (psi, len(s), tail, psi + tail)
                print(f"  case {k + 1}: Psi({L:,}, {y1:,}) = {psi:,}; {len(s):,} smooth s <= {M:,}; "
                      f"sum = {tail:,}; identity C = {psi + tail:,} (owner {OWNER_C[k]:,}) {stamp()}")
    del arr
    c1p = os.path.join(cache, "s56_cnt1.npy")
    c1 = np.load(c1p) if os.path.exists(c1p) else None
    if c1 is not None:
        for k in range(len(CASES)):
            print(f"  case {k + 1}: band sieve {int(c1[k]):,}, identity {res[k][3]:,}, owner {OWNER_C[k]:,}: "
                  f"differences {res[k][3] - int(c1[k])}, {res[k][3] - OWNER_C[k]}")
    np.save(os.path.join(cache, "s56_cnt2.npy"), np.array([res[k] for k in range(len(CASES))], dtype=np.int64))


# ---------------------------------------------------------------- A3: leading terms and the owner's model
def dickman(umax=40.0, h=1e-4):
    n = int(round(umax / h)) + 1
    u = np.arange(n) * h
    r = np.ones(n)
    k = int(round(1 / h))
    for i in range(k + 1, n):
        r[i] = r[i - 1] - 0.5 * h * (r[i - 1 - k] / u[i - 1] + r[i - k] / u[i])
    return u, r


U, RHO = dickman()


def D(x):
    return np.interp(np.asarray(x, dtype=np.float64), U, RHO, right=0.0)


def lead_frac(lnL, lny1, lny2, n=400):
    """C / L by the leading terms: D(u) + integral_0^eta D(v ln y2 / ln y1) dv / (1 + eta - v)."""
    lnL, lny1, lny2 = np.broadcast_arrays(np.asarray(lnL, float), np.asarray(lny1, float), np.asarray(lny2, float))
    eta = np.maximum(lnL / lny2 - 1, 0)
    w = (np.arange(n) + 0.5) / n
    v = eta[..., None] * w
    integ = np.sum(D(v * (lny2 / lny1)[..., None]) / (1 + eta[..., None] - v), axis=-1) * eta / n
    return D(lnL / lny1) + integ


def part_a3(cache):
    T = Tab(cache)
    print("== A3: the leading terms against the exact counts ==")
    for (q, y1, L), oc in zip(CASES, OWNER_C):
        lq = math.log(q)
        a, b = math.log(y1) / lq, 1.0
        eta = math.log(L) / math.log(q) - 1
        owner = float(D(b * (1 + eta) / a)) + math.log1p(eta)
        gen = float(lead_frac(math.log(L), math.log(y1), math.log(q)))
        print(f"  q = {q:,}, y1 = {y1:,}, L = {L:,}: exact {oc / L:.5f}; D(b(1+eta)/a) + ln(1+eta) = {owner:.4f} "
              f"(eta = {eta:.4f}, a/b = {a:.4f}, eta <= a/b: {eta <= a / b}); general form {gen:.4f}")
    print("== A3: the owner's model at L*(q): d = e^-g/ln, theta(y) = y; least ln q with a band class above "
          "EXP(kappa) ==")
    agrid = np.round(np.arange(0.10, 0.951, 0.01), 2)
    bgrid = np.round(np.arange(0.40, 0.9991, 0.01), 3)
    A, B = np.meshgrid(agrid, bgrid, indexing="ij")
    ok = A < B
    for kap in (1.0, 0.875, 0.5, 0.25):
        found = None
        for x in np.arange(10.0, 600.01, 0.5):
            d = EGM / x
            LoQ = 1 / (-math.log1p(-d))
            lnL = x + math.log(LoQ)
            f = lead_frac(lnL, A * x, B * x)
            rho = f * B / A
            t = rho / kap
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = kap * LoQ * d * (1 - t + t * np.log(t))
            cost = np.exp((B - 1) * x) - np.exp((A - 1) * x)
            mg = np.where(ok & (t < 1) & (2 * B * x > lnL), gain - cost, -np.inf)
            if np.max(mg) > 0:
                j = np.unravel_index(np.argmax(mg), mg.shape)
                found = (x, A[j], B[j], rho[j])
                break
        if found:
            print(f"  kappa = {kap}: from ln q = {found[0]:.1f}; band q^{found[1]:.2f}..q^{found[2]:.2f}, "
                  f"rho = {found[3]:.3f}")
        else:
            print(f"  kappa = {kap}: none to ln q = 600")
    print("== A3: the chain cells at L*(q) under the owner's model (row r = q^c, tilt 1 - c, band r^a'..r) ==")
    cgrid = np.round(np.arange(0.50, 0.9951, 0.005), 3)
    apgrid = np.round(np.arange(0.20, 0.901, 0.01), 2)
    Cc, Ap = np.meshgrid(cgrid, apgrid, indexing="ij")
    for x in np.arange(20.0, 3000.01, 2.0):
        d = EGM / x
        LoQ = 1 / (-math.log1p(-d))
        lnL = x + math.log(LoQ)
        lnr = Cc * x
        f = lead_frac(lnL, Ap * lnr, lnr)
        rho = f / Ap
        dr = EGM / lnr
        mg = np.exp((Cc - 1) * x) - np.exp((Ap * Cc - 1) * x) + rho * LoQ * dr * np.log(1 / (1 - Cc)) - 1
        mg = np.where(2 * lnr > lnL, mg, np.inf)
        if np.min(mg) < 0:
            j = np.unravel_index(np.argmin(mg), mg.shape)
            print(f"  first broken cell from ln q = {x:.0f}: row q^{Cc[j]:.3f}, band r^{Ap[j]:.2f}..r, "
                  f"rho = {rho[j]:.3f}, margin / theta(q) = {mg[j]:.4f}")
            for c0 in (0.95,):
                jj = np.argmin(np.abs(cgrid - c0))
                k = int(np.argmin(mg[jj]))
                print(f"    at the row q^{c0}: least margin / theta(q) {mg[jj, k]:.4f} (band r^{apgrid[k]:.2f}..r)")
            break
    print(f"  {stamp()}")


# ---------------------------------------------------------------- the proved bounds
def cost_up(T, lny1, lny2, lnN):
    """(theta(y2) - theta(y1)) / N, upper bound."""
    a = float(T.thr(lny2, "hi")[0]) * math.exp(lny2 - lnN)
    b = float(T.thr(lny1, "lo")[0]) * math.exp(lny1 - lnN) if lny1 > 0 else 0.0
    return a - b


def ratio_up(T, lnlo, lnhi):
    """Upper bound of the product of (1 - 1/p) over lo < p <= hi."""
    if lnhi <= lnlo:
        return 1.0
    if lnhi <= LNXMAX:
        return math.exp(float(T.lnd(lnhi, "lo")[0] - T.lnd(lnlo, "lo")[0]))
    return min(1.0, math.exp(-(s1(T, lnhi, "lo") - s1(T, lnlo, "hi"))))


def ratio_lo(T, lnlo, lnhi):
    if lnhi <= lnlo:
        return 1.0
    if lnhi <= LNXMAX:
        return math.exp(float(T.lnd(lnhi, "lo")[0] - T.lnd(lnlo, "lo")[0]))
    return math.exp(-(s1(T, lnhi, "hi") - s1(T, lnlo, "lo")) - math.exp(-lnlo))


def gf_exp_margins(a, d, kap, cpl):
    """Per column: GF margin K(a, kap d) - cost/L and EXP margin kap d I(a/(kap d)) - cost/L (None if a >= kap d)."""
    b = kap * d
    if a >= b:
        return None, None
    return Kb(a, b) - cpl, b * Iexp(a / b) - cpl


def free_case(T, lnq, lny1, lnL, kaps, N=2000):
    """Machine q = y2 (band (y1, q]), the length L: per-column margins, rho bound, cost/L."""
    f = frac_up(T, lnL, lny1, lnq, N)
    dy1 = math.exp(float(T.lnd(lny1, "hi")[0]))
    d_lo = math.exp(float(T.lnd(lnq, "lo")[0]))
    a = f * dy1
    cpl = cost_up(T, lny1, lnq, lnL)
    out = [gf_exp_margins(a, d_lo, k, cpl) for k in kaps]
    return out, a / d_lo, cpl, f


def lstar_case(T, lnQa, lnQb, lny1, lny2, kaps, N=2000):
    """Every machine with Qa <= q <= Qb at its own L*(q): band (y1, y2], y2 <= Qa. Per-column margins."""
    d_lo = math.exp(float(T.lnd(lnQb, "lo")[0]))
    d_hi = math.exp(float(T.lnd(lnQa, "hi")[0]))
    th_lo = float(T.thr(lnQa, "lo")[0])
    th_hi = float(T.thr(lnQb, "hi")[0])
    lnL_lo = lnQa + math.log(th_lo) - math.log(-math.log1p(-d_hi))
    lnL_hi = lnQb + math.log(th_hi) - math.log(-math.log1p(-d_lo))
    lnL_hi += math.log1p(math.exp(-lnL_hi))
    f = frac_up(T, lnL_hi, lny1, lny2, N) + float(T.pir(lny2, "hi")[0]) * math.exp(lny2 - lnL_lo)
    dy1 = math.exp(float(T.lnd(lny1, "hi")[0]))
    a = f * dy1 * ratio_up(T, lny2, lnQa)
    cpl = cost_up(T, lny1, lny2, lnL_lo)
    out = [gf_exp_margins(a, d_lo, k, cpl) for k in kaps]
    return out, a / d_lo, cpl, lnL_lo, lnL_hi, 3 * lny1 >= lnL_hi


def chain_case(T, lnQa, lnQb, lnr, lny1, lny2, N=2000):
    """The chain cell (machine r, tilt z_r = 1 - d_q/d_r, L = L*(q)) for every q in [Qa, Qb], band (y1, y2],
    y2 <= r < Qa. Returns an upper bound of margin / theta(q) (broken where negative)."""
    d_lo = math.exp(float(T.lnd(lnQb, "lo")[0]))
    d_hi = math.exp(float(T.lnd(lnQa, "hi")[0]))
    th_lo = float(T.thr(lnQa, "lo")[0])
    th_hi = float(T.thr(lnQb, "hi")[0])
    lnL_lo = lnQa + math.log(th_lo) - math.log(-math.log1p(-d_hi))
    lnL_hi = lnQb + math.log(th_hi) - math.log(-math.log1p(-d_lo))
    lnL_hi += math.log1p(math.exp(-lnL_hi))
    f = frac_up(T, lnL_hi, lny1, lny2, N) + float(T.pir(lny2, "hi")[0]) * math.exp(lny2 - lnL_lo)
    dy1 = math.exp(float(T.lnd(lny1, "hi")[0]))
    a = f * dy1 * ratio_up(T, lny2, lnr)           # mean_r / L
    w = ratio_up(T, lnr, lnQa)                     # d_q / d_r
    lz = -math.log1p(-w)
    # margin < theta(q) [a lz / (-ln(1 - d_q)) - 1] + cost + a lz ; theta(q) >= th_lo Qa
    br = a * lz / (-math.log1p(-d_lo)) - 1
    cst = cost_up(T, lny1, lny2, lnQa) / th_lo
    extra = a * lz / th_lo * math.exp(-lnQa)
    return br + cst + extra, a, lz, w


def z_case(T, lnQa, lnQb, lny1, lny2, lnL, lnm, kap, f=None, cpl=None, N=2000):
    """Theorem Z with the band (y1, y2] in phase, the other rows up to m through the mean of V, the rows above
    m >= L - 1 through lemma K; machines Qa <= q <= Qb, m < Qa. Per-column margin against LEM(kap)."""
    if lnm >= lnQa or lnm < lnL:
        return -math.inf, 1.0, 0.0
    if f is None:
        f = frac_up(T, lnL, lny1, lny2, N)
    if cpl is None:
        cpl = cost_up(T, lny1, lny2, lnL)
    dy1 = math.exp(float(T.lnd(lny1, "hi")[0]))
    A = f * dy1
    r_lo = ratio_lo(T, lny2, lnm)                  # d_m / d_y2
    R_up = ratio_up(T, lny2, lnQa)                 # d_q / d_y2
    d_lo = math.exp(float(T.lnd(lnQb, "lo")[0]))
    mL = math.exp(lnm - lnL)
    L = math.exp(lnL)
    Tt = 50.0
    for _ in range(6):
        s = ((math.e - 1) * f + Tt / L) / mL
        x = R_up * math.exp(s) / r_lo
        if x >= 1:
            return -math.inf, x, s
        main = A * r_lo * math.log1p(-x)          # per column
        Tt = 2 * abs(main) * L + 50.0
    s = ((math.e - 1) * f + Tt / L) / mL
    x = R_up * math.exp(s) / r_lo
    if x >= 1:
        return -math.inf, x, s
    main = A * r_lo * math.log1p(-x)
    assert Tt >= abs(main) * L + 50.0 - 1e-6       # the tail is below e^-50 of the main term
    return -cpl + main - math.log1p(-kap * d_lo), x, s


def part_ins(cache):
    T = Tab(cache)
    print("== INS: A2's columns from the exact counts; the two-term bound against them ==")
    c1 = np.load(os.path.join(cache, "s56_cnt1.npy"))
    for (q, y1, L), C in zip(CASES, c1):
        C = int(C)
        lq, l1, lL = math.log(q), math.log(y1), math.log(L)
        dq = math.exp(float(T.lnd(lq, "lo")[0]))
        dy1 = math.exp(float(T.lnd(l1, "lo")[0]))
        fair = dq / dy1
        rho = C * dy1 / (L * dq)
        cost = float(T.thr(lq, "lo")[0]) * q - float(T.thr(l1, "lo")[0]) * y1
        lk = [L * Kb(rho * dq, k * dq) if rho < k else float("nan") for k in (1.0, 0.875)]
        fu = frac_up(T, lL, l1, lq, 4000)
        print(f"  q = {q:,}, ({y1:,}, q], L = {L:,}: C/L = {C / L:.5f}, fair {fair:.5f}, rho = {rho:.5f}, "
              f"cost {cost:,.0f}, L K at 1: {lk[0]:,.0f}, at 7/8: {lk[1]:,.0f}; L K / cost at 7/8 "
              f"{lk[1] / cost:.4f}")
        print(f"      two-term bound of C: {fu * L:,.0f} = {fu / (C / L):.5f} of C "
              f"(3 ln y1 >= ln L: {3 * l1 >= lL})")
    print("== INS: test case, the cell (3, 2) at L = q (band (1, 2], machine 3, tilt 1 - d_q / d_3) ==")
    for q in (101, 1_009, 10_007, 100_003, 1_000_003, 10_000_019):
        lq = math.log(q)
        dq = math.exp(float(T.lnd(lq, "lo")[0]))
        z3 = 1 - 3 * dq
        for C, lab in (((q + 1) // 2, "odd columns"), ((q - 1) // 2, "even columns")):
            mg = math.log(2) + C * (2 / 3) * (-math.log(z3)) + q * math.log1p(-dq)
            print(f"  q = {q:,}: C = {C:,} ({lab}): margin {mg:,.2f}")
    print("== INS: test case, the instance of session 54 through z_case with y1 = 1 (band (1, 12,983]) ==")
    C, L = 54_862_052, 1_000_000_001
    lnL = math.log(L)
    th = float(T.thr(math.log(12_983), "lo")[0]) * 12_983
    for lq in (339.0, 340.0, 341.0):
        mg, x, s = z_case(T, lq - (1.0 if lq == 339.0 else 0.0) * 0, lq, 0.0, math.log(12_983), lnL,
                          math.log(64e9), 1.0, f=C / L, cpl=th / L)
        print(f"  machines with ln q in [{lq}, {lq}]: margin against LEM(1) {mg * L:,.1f} (x = {x:.5f}, "
              f"s = {s:.6f})")
    mg, x, s = z_case(T, 339.0, 341.0, 0.0, math.log(12_983), lnL, math.log(64e9), 1.0, f=C / L, cpl=th / L)
    print(f"  every machine with 339 <= ln q <= 341: margin {mg * L:,.1f}")
    print(f"  {stamp()}")


def part_b2(cache):
    T = Tab(cache)
    print("== B2: band (y1, q] on the machine q, a free length L: proved instances against GF and EXP ==")
    kaps = (1.0, 0.875, 0.5)
    alphas = np.round(np.arange(0.20, 0.801, 0.05), 3)
    first = {}
    for x in list(np.arange(12.0, 40.0, 0.5)) + list(np.arange(40.0, 200.01, 2.0)):
        if len(first) == 2 * len(kaps):
            break
        best = {}
        for al in alphas:
            lny1 = al * x
            for lnM in np.arange(0.5, 0.9 * x, 0.5):
                lnL = x + lnM
                res, rho, cpl, f = free_case(T, x, lny1, lnL, kaps, N=400)
                for k, (g, e) in zip(kaps, res):
                    if g is None:
                        continue
                    for lab, v in (("GF", g), ("EXP", e)):
                        key = (lab, k)
                        if key not in best or v / cpl > best[key][0]:
                            best[key] = (v / cpl, al, lnM, rho)
        for key, (v, al, lnM, rho) in best.items():
            if key not in first and v > 0:
                res, rho2, cpl, f = free_case(T, x, al * x, x + lnM, kaps, N=8000)
                k = key[1]
                g, e = res[kaps.index(k)]
                vv = g if key[0] == "GF" else e
                if vv is not None and vv > 0:
                    first[key] = (x, al, lnM, rho2, vv / cpl, f)
                    print(f"  {key[0]}({k}): first proved at ln q = {x}: y1 = q^{al}, L = q e^{lnM:.2f} "
                          f"(L = q^{1 + lnM / x:.3f}), rho <= {rho2:.4f}, C/L <= {f:.4f}, L K / cost - 1 "
                          f"= {vv / cpl:.4f} (3 ln y1 >= ln L: {3 * al * x >= x + lnM}) {stamp()}")
    print(f"  {stamp()}")


def part_b4(cache):
    T = Tab(cache)
    print("== B4: band classes at L*(q) against GF and EXP; every machine with ln q in [x, x + 0.25] ==")
    kaps = (1.0, 0.875, 0.5)
    ag = np.round(np.arange(0.20, 0.701, 0.02), 2)
    bg = np.round(np.arange(0.50, 0.991, 0.01), 2)
    first = {}
    for x in np.arange(15.0, 160.01, 0.5):
        if len(first) == 2 * len(kaps):
            break
        best = {}
        for a in ag:
            for b in bg:
                if b <= a or 2 * b * x < x + 1:
                    continue
                res, rho, cpl, lnLlo, lnLhi, exact = lstar_case(T, x, x + 0.25, a * x, b * x, kaps, N=300)
                for k, (g, e) in zip(kaps, res):
                    if g is None:
                        continue
                    for lab, v in (("GF", g), ("EXP", e)):
                        key = (lab, k)
                        if key not in first and (key not in best or v / cpl > best[key][0]):
                            best[key] = (v / cpl, a, b)
        for key, (v, a, b) in best.items():
            if key in first or v <= 0:
                continue
            res, rho, cpl, lnLlo, lnLhi, exact = lstar_case(T, x, x + 0.25, a * x, b * x, kaps, N=8000)
            g, e = res[kaps.index(key[1])]
            vv = g if key[0] == "GF" else e
            if vv is not None and vv > 0:
                first[key] = (x, a, b)
                print(f"  {key[0]}({key[1]}) at L*(q): every machine with {x} <= ln q <= {x + 0.25}: band "
                      f"q^{a}..q^{b}, rho <= {rho:.4f}, L K / cost - 1 >= {vv / cpl:.4f}, ln L* in "
                      f"[{lnLlo:.2f}, {lnLhi:.2f}], two-term exact: {exact} {stamp()}")
    print(f"  {stamp()}")
    np.save(os.path.join(cache, "s56_b4first.npy"), np.array([[k[1], v[0], v[1], v[2], k[0] == 'GF']
                                                             for k, v in first.items()]))


def part_b4c(cache):
    T = Tab(cache)
    print("== B4: the chain cells at L*(q) (row r = q^c, band (r^a', r]); every machine with ln q in [x, x + w] ==")
    cg = np.round(np.arange(0.80, 0.9951, 0.005), 3)
    apg = np.round(np.arange(0.25, 0.601, 0.01), 2)
    found = None
    for x in list(np.arange(50.0, 400.0, 10.0)) + list(np.arange(400.0, 3001.0, 25.0)):
        best = (math.inf, None)
        for c in cg:
            for ap in apg:
                lnr = c * x
                if 3 * ap * lnr < x + math.log(x) + 1:      # keep the two-term bound exact
                    continue
                mg, a, lz, w = chain_case(T, x, x + 1e-3 * x, lnr, ap * lnr, lnr, N=300)
                if mg < best[0]:
                    best = (mg, (c, ap))
        print(f"  ln q = {x:.0f}: least margin / theta(q) {best[0]:.5f} at row q^{best[1][0]}, band r^{best[1][1]}")
        if best[0] < 0:
            c, ap = best[1]
            mg, a, lz, w = chain_case(T, x, x + 1e-3 * x, c * x, ap * c * x, c * x, N=8000)
            if mg < 0:
                found = (x, c, ap, mg)
                print(f"  chain cell broken (proved): every machine with {x} <= ln q <= {x * 1.001:.1f}, row "
                      f"q^{c}, band (r^{ap}, r], margin / theta(q) <= {mg:.5f}, mean/L {a:.5f}, ln(1/z) {lz:.4f}")
                break
    print(f"  {stamp()}")


def part_b3(cache):
    T = Tab(cache)
    print("== B3: theorem Z with a band against LEM(kappa), lengths below q ==")
    for kap in (0.875, 0.5):
        found = None
        for x in np.arange(40.0, 2001.0, 10.0):          # ln q
            best = (-math.inf, None)
            for lny2 in np.unique(np.round(np.geomspace(8.0, 0.4 * x, 25), 2)):
                for al in (0.34, 0.37, 0.40, 0.45, 0.5, 0.55):
                    lny1 = al * lny2
                    for lnM in np.linspace(1.0, max(1.0, 3 * lny1 - lny2), 12):
                        lnL = lny2 + lnM
                        if lnL > 0.4 * x:
                            continue
                        f = frac_up(T, lnL, lny1, lny2, 200)
                        cpl = cost_up(T, lny1, lny2, lnL)
                        for j in (6, 10, 14):
                            lnm = lnL + j * math.log(2)
                            mg, xx, s = z_case(T, x, x + 1.0, lny1, lny2, lnL, lnm, kap, f=f, cpl=cpl)
                            if mg > best[0]:
                                best = (mg, (lny2, al, lnM, j))
            if best[0] > 0:
                lny2, al, lnM, j = best[1]
                lnL = lny2 + lnM
                mg, xx, s = z_case(T, x, x + 1.0, al * lny2, lny2, lnL, lnL + j * math.log(2), kap, N=8000)
                if mg > 0:
                    found = x
                    print(f"  LEM({kap}) exceeded through Z (proved): every machine with {x} <= ln q <= {x + 1}: "
                          f"band (e^{al * lny2:.2f}, e^{lny2:.2f}], L = e^{lnL:.2f}, m = 2^{j} L, margin per "
                          f"column {mg:.3e} (total e^{math.log(mg) + lnL:.2f}), x = {xx:.4f}, s = {s:.2e} {stamp()}")
                    break
        if found is None:
            print(f"  LEM({kap}): no proved instance to ln q = 2000 on this grid")
    print(f"  {stamp()}")


def part_sweep(cache):
    T = Tab(cache)
    print("== SWEEP: the instances at L*(q) with the band fixed, intervals of 0.25 in ln q ==")
    for kap, lab, a, b, x0, x1 in ((1.0, "GF", 0.44, 0.77, 24.5, 200.0), (0.875, "GF", 0.38, 0.85, 33.0, 200.0),
                                   (0.875, "EXP", 0.38, 0.85, 33.5, 200.0), (0.5, "GF", 0.32, 0.94, 90.5, 300.0),
                                   (0.5, "EXP", 0.32, 0.94, 90.5, 300.0)):
        bad, least = [], math.inf
        for x in np.arange(x0, x1, 0.25):
            res, rho, cpl, lo, hi, ex = lstar_case(T, x, x + 0.25, a * x, b * x, (kap,), N=1500)
            g, e = res[0]
            v = g if lab == "GF" else e
            if v is None or v <= 0:
                bad.append(x)
            else:
                least = min(least, v / cpl)
        print(f"  {lab}({kap}), band q^{a}..q^{b}: intervals [{x0}, {x1}] with 0 to prove: {len(bad)} "
              f"(first {bad[:3]}); least L K / cost - 1 elsewhere {least:.4f}")
    print("== SWEEP: the chain cell, row q^0.97, band (r^0.35, r], intervals [x, 1.001 x] ==")
    bad = []
    for x in np.arange(425.0, 3001.0, 25.0):
        mg, a, lz, w = chain_case(T, x, 1.001 * x, 0.97 * x, 0.35 * 0.97 * x, 0.97 * x, N=1500)
        if mg >= 0:
            bad.append(x)
    print(f"  ln q = 425..3000 by 25: intervals not proved {len(bad)} (first {bad[:3]})")
    print("== SWEEP: kappa = 1/4 and 1/8 at L*(q), the two-term bound, band grid a 0.20..0.50, b 0.90..0.995 ==")
    for kap in (0.25, 0.125):
        found = None
        for x in np.arange(150.0, 4001.0, 25.0):
            for a in np.arange(0.20, 0.501, 0.02):
                for b in np.arange(0.90, 0.9951, 0.005):
                    res, rho, cpl, lo, hi, ex = lstar_case(T, x, x + 0.25, a * x, b * x, (kap,), N=300)
                    g, e = res[0]
                    if g is not None and g > 0:
                        res, rho, cpl, lo, hi, ex = lstar_case(T, x, x + 0.25, a * x, b * x, (kap,), N=4000)
                        g, e = res[0]
                        if g is not None and g > 0:
                            found = (x, a, b, rho, g / cpl, e is not None and e > 0)
                            break
                if found:
                    break
            if found:
                break
        print(f"  kappa = {kap}: " + (f"GF proved at L*(q) for every machine with {found[0]} <= ln q <= "
                                      f"{found[0] + 0.25}: band q^{found[1]:.2f}..q^{found[2]:.3f}, rho <= "
                                      f"{found[3]:.4f}, L K / cost - 1 = {found[4]:.4f}; EXP too: {found[5]}"
                                      if found else "none on the grid to ln q = 4000"))
    print(f"  {stamp()}")


def primes_small(n):
    return [p for p in range(2, n + 1) if all(p % k for k in range(2, int(p ** 0.5) + 1))]


def phases(free):
    """Every phase tuple of the free rows: array (count, rows); the row p strikes n iff n = -phi mod p."""
    grids = np.meshgrid(*[np.arange(p) for p in free], indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def part_b6(cache):
    print("== B6: the conditional step with shared phases, by enumeration ==")
    for q, band, L in ((13, (3, 5), 20), (17, (5, 11), 24), (19, (2, 7), 26)):
        rows = primes_small(q)
        free = [p for p in rows if not (band[0] < p <= band[1])]
        bp = [p for p in rows if band[0] < p <= band[1]]
        cols = [n for n in range(1, L + 1) if all(n % p for p in bp)]
        ph = phases(free)
        cls = np.stack([(-ph[:, j]) % p for j, p in enumerate(free)], axis=1)      # the class each row strikes
        checked = diff = 0
        for i, c in enumerate(cols):
            earlier = cols[:i]
            key = np.empty_like(cls)
            for j, p in enumerate(free):
                ec = set(e % p for e in earlier)
                key[:, j] = np.where(np.isin(cls[:, j], list(ec)) if ec else False, cls[:, j], -1)
            missed = np.all(cls != np.array([c % p for p in free]), axis=1)
            uk, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            tot = np.bincount(inv)
            mis = np.bincount(inv, weights=missed.astype(np.float64))
            for g in range(len(uk)):
                kk = uk[g]
                forced = any(kk[j] >= 0 and kk[j] == c % p for j, p in enumerate(free))
                if forced:
                    pred = Fraction(0)
                else:
                    pred = Fraction(1)
                    for j, p in enumerate(free):
                        ec = set(e % p for e in earlier)
                        if kk[j] < 0 and (c % p) not in ec:
                            pred *= Fraction(p - len(ec) - 1, p - len(ec))
                got = Fraction(int(round(mis[g])), int(tot[g]))
                checked += 1
                diff += got != pred
        print(f"  machine 2..{q}, band ({band[0]}, {band[1]}], L = {L} ({len(cols)} fixed columns, "
              f"{len(ph):,} phase tuples): {checked:,} (column, history) cells, {diff} differences")
    print("== B6 check: exact covering of the fixed columns against the independent covering, L >= q ==")
    for q in (13, 17, 19):
        rows = primes_small(q)
        dq = math.prod(Fraction(p - 1, p) for p in rows)
        bounds = [1] + rows
        cells = above = 0
        lo, hi = math.inf, 0.0
        zero_at = []
        worst = None
        for i1, y1 in enumerate(bounds):
            for y2 in rows:
                if y2 <= y1:
                    continue
                bp = [p for p in rows if y1 < p <= y2]
                free = [p for p in rows if not (y1 < p <= y2)]
                if not free:
                    continue
                delta = float(dq / math.prod(Fraction(p - 1, p) for p in bp))
                ph = phases(free).astype(np.int16)
                Lmax = 2 * q + 20
                n = np.arange(1, Lmax + 1, dtype=np.int16)
                struck = np.zeros((len(ph), Lmax), dtype=bool)
                for j, p in enumerate(free):
                    struck |= ((n[None, :] + ph[:, j:j + 1]) % p) == 0
                fixed = np.array([all(int(v) % p for p in bp) for v in n])
                ok = np.ones(len(ph), dtype=bool)
                for L in range(1, Lmax + 1):
                    if fixed[L - 1]:
                        ok &= struck[:, L - 1]
                    if L < q:
                        continue
                    pt = ok.mean()
                    C = int(fixed[:L].sum())
                    pi = (1 - delta) ** C
                    cells += 1
                    r = pt / pi
                    if r > 1:
                        above += 1
                        if worst is None or r > worst[0]:
                            worst = (r, y1, y2, L)
                    lo, hi = min(lo, r), max(hi, r)
                    if pt == 0:
                        zero_at.append(L)
                        break
        print(f"  machine 2..{q}: {cells:,} cells (band, L >= q, up to the first L with no start left): "
              f"ratio exact / independent from {lo:.4g} to {hi:.4g}; cells above 1: {above}"
              + (f" (largest {worst[0]:.4f} at band ({worst[1]}, {worst[2]}], L = {worst[3]})" if worst else "")
              + f"; first L with exact covering 0: least {min(zero_at)}, largest {max(zero_at)}")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    part = sys.argv[1].upper()
    cache = sys.argv[2]
    {"GATE": part_gate, "CNT1": part_cnt1, "CNT2": part_cnt2, "A3": part_a3, "INS": part_ins, "B2": part_b2,
     "B3": part_b3, "B4": part_b4, "B4C": part_b4c, "SWEEP": part_sweep, "B6": part_b6}[part](cache)
