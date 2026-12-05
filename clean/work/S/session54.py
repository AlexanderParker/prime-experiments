"""Session 54, line S, one tooth: aligned windows, the gate, the chain, the step law graded by the count.

Machine q: rows the primes up to q, the row p strikes n iff p | n. X_L = openings among L consecutive columns.
  Phi(L, y)  = #{n in 1..L with no prime factor <= y}
  D_k(L)     = P(X_L <= k, column L+1 open) - d P(X_L <= k);  D_k P^2 = P sum_{j<=k} y_j - A C_k
Parts (run from work/S; <cache> = scratch directory):
  SIEVE <cache>   the primes to 10^9
  A1    <cache>   the three exhibits; the owner's family; home windows, one-sided and centred
  A1Y   <cache>   every y by a sieve of 1..W(q); the least q with a break
  A1H   <cache>   a machine y on its own one-sided home window, any length
  A1C   <cache>   centred windows: a machine alone, and at L = W(q)
  A1D   <cache>   the centred home window with the count above the mean; the thin margins in 60 digits
  A1F   <cache>   the length 4q
  A1Z   <cache>   the least instances of A1Y in 60 digits
  A3    <cache>   the band factor in one tooth
  A5    <cache>   gap tables, the merge law, 2..31, the ratios of the step law
  A6    <cache>   the recursion of D through an easy row, DK, NC at a tilt
  B2    <cache>   the chain identity of the step law, tops 5..23
  B3    <cache>   DK on the base machines, L <= 57; NC on the small machines
  T     <cache>   the gate on the chain, top 49,999
  T2    <cache>   the same gate with centred windows
  T3    <cache>   chain cells at other lengths, tops by d_q
  Z0    <cache>   the aligned class at z = 0: the proved lower bound of N(L)/P against (1 - d_q)^L
  Z1    <cache>   the instance of Z0 in 60 digits
"""
import math
import os
import sys
import time
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

import session52 as s52
import session53 as s53

getcontext().prec = 60
T0 = time.time()
ROWS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]


def W_of(q):
    return (q * q - 1) // 6 - ((q + 1) // 6 + 1) + 1


def stamp():
    return f"[{time.time() - T0:.0f}s]"


# ---------------------------------------------------------------- the primes
def part_sieve(cache, N=1_000_000_000):
    half = N // 2                                   # index i <-> the odd number 2i + 1
    arr = np.ones(half, dtype=bool)
    arr[0] = False
    for p in s52.primes_to(math.isqrt(N))[1:]:
        p = int(p)
        arr[(p * p) // 2::p] = False
    idx = np.flatnonzero(arr)
    pr = np.empty(len(idx) + 1, dtype=np.uint32)
    pr[0] = 2
    pr[1:] = 2 * idx + 1
    np.save(os.path.join(cache, "s54_primes.npy"), pr)
    print(f"primes to {N:,}: {len(pr):,} {stamp()}")


class Primes:
    def __init__(self, cache):
        self.pr = np.load(os.path.join(cache, "s54_primes.npy"))

    def pi(self, x):
        return np.searchsorted(self.pr, np.asarray(x, dtype=np.uint32), side="right")

    def upto(self, q):
        return self.pr[:int(self.pi(q))].astype(np.int64)


def dec_d(pl):
    d = Decimal(1)
    for p in pl:
        d = d * (int(p) - 1) / int(p)
    return d


def dec_theta(pl):
    return sum((Decimal(int(p)).ln() for p in pl), Decimal(0))


def rate_poisson(rho):
    return 1 - rho + rho * np.log(rho)


def rate_binomial(ph, d):
    return ph * np.log(ph / d) + (1 - ph) * np.log((1 - ph) / (1 - d))


def phi_all(L, pl):
    """Phi(L, p) for every prime p of pl (all the primes up to max(pl), ascending): a sieve of 1..L."""
    arr = np.ones(L + 1, dtype=bool)
    arr[0] = False
    cnt = L
    out = np.empty(len(pl), dtype=np.int64)
    rt = math.isqrt(L)
    for i, p in enumerate(pl):
        p = int(p)
        if p <= rt:
            sl = arr[p::p]
            cnt -= int(np.count_nonzero(sl))
            sl[:] = False
        elif p <= L:
            cnt -= 1                                # p itself is the one multiple still open
        out[i] = cnt
    return out


# ---------------------------------------------------------------- A1
def part_a1(cache):
    PS = Primes(cache)
    pi = PS.pi

    def low(q, y, L, z):
        pl = PS.upto(q)
        ny = int(pi(y))
        nxt = int(PS.pr[ny])
        assert int(pl[-1]) == q and L < nxt * nxt
        piL = int(pi(L))
        Phi = 1 + piL - ny
        dq, dy, th = dec_d(pl), dec_d(pl[:ny]), dec_theta(pl[:ny])
        zz = Decimal(str(z))
        mean, Ld = Phi * dq / dy, L * dq
        ex, e1, e2 = -th + mean * zz.ln(), -Ld * (1 - zz), L * (1 - dq + dq * zz).ln()
        print(f"q = {q:,}, W = {W_of(q):,}, y = {y:,} (prime: {int(PS.pr[ny - 1]) == y}), L = {L:,}, next prime {nxt:,}")
        print(f"  pi(L) = {piL:,}, pi(y) = {ny:,}, Phi = {Phi:,}")
        print(f"  d_q = {dq:.13f}, d_y = {dy:.13f}, ln P_y = {th:.4f}")
        print(f"  L d_q = {Ld:.2f}, aligned mean = {mean:.2f}, ratio = {mean / Ld:.5f}")
        print(f"  z = {z}: ln exhibit = {ex:.2f}; -L d (1 - z) = {e1:.2f}; L ln(1 - d + d z) = {e2:.2f}")
        print(f"  above the exponential form by {ex - e1:.2f}, above the binomial form by {ex - e2:.2f}")

    def home(q, L, z):
        pl = PS.upto(q)
        piL, nq = int(pi(L)), len(pl)
        cnt = 1 + piL - nq
        dq, th = dec_d(pl), dec_theta(pl)
        zz = Decimal(str(z))
        Ld = L * dq
        ex, e1, e2 = -th + cnt * zz.ln(), Ld * (zz - 1), L * (1 - dq + dq * zz).ln()
        print(f"q = {q:,} home, W = {W_of(q):,}, L = {L:,}: pi(L) = {piL:,}, pi(q) = {nq:,}, count = {cnt:,}")
        print(f"  L d_q = {Ld:.2f}, ratio = {cnt / Ld:.5f}, ln P = {th:.2f}")
        print(f"  z = {z}: ln exhibit = {ex:.2f}; L d (z - 1) = {e1:.2f}; L ln(1 - d + d z) = {e2:.2f}")
        print(f"  above by {ex - e1:.2f} and {ex - e2:.2f}")

    print("== A1: the exhibits ==")
    low(49_999, 20_411, 416_641_667, "0.94")
    low(29_989, 11_987, 144_168_048, "0.94")
    home(199_999, 926_353_108, "1.11")
    print(stamp())

    pl = PS.upto(200_050)
    pf = pl.astype(np.float64)
    logd = np.cumsum(np.log1p(-1.0 / pf))
    theta = np.cumsum(np.log(pf))

    print("== A1: the owner's family, y a prime, L = min(W, nextprime(y)^2 - 1), Phi from prime counts ==")
    for q in (19_997, 24_989, 29_989, 49_999):
        n = int(pi(q))
        W = W_of(q)
        nxt = pl[1:n + 1]
        L = np.minimum(W, nxt * nxt - 1)
        Phi = 1 + pi(L) - np.arange(1, n + 1)
        dq = math.exp(logd[n - 1])
        mean = Phi * np.exp(logd[n - 1] - logd[:n])
        Ld = L * dq
        z = 0.94
        m1 = -theta[:n] + mean * math.log(z) + Ld * (1 - z)
        m2 = -theta[:n] + mean * math.log(z) - L * math.log(1 - dq + dq * z)
        rho = mean / Ld
        o1 = Ld * rate_poisson(rho) - theta[:n]
        o2 = L * rate_binomial(mean / L, dq) - theta[:n]
        near = pl[:n] >= 0.5 * math.sqrt(W)             # the family near the square root of W
        low_side = (rho < 1) & near
        m1 = np.where(near, m1, -np.inf)
        m2 = np.where(near, m2, -np.inf)
        i1, i2 = int(np.argmax(m1)), int(np.argmax(m2))
        j1 = int(np.argmax(np.where(low_side, o1, -np.inf)))
        j2 = int(np.argmax(np.where(low_side, o2, -np.inf)))
        print(f"q = {q:,}: at z = 0.94 best margin over exp {m1[i1]:,.1f} (y = {pl[i1]:,}, L = {int(L[i1]):,}, "
              f"rho = {rho[i1]:.5f}); over binomial {m2[i2]:,.1f} (y = {pl[i2]:,})")
        print(f"   at the best tilt z = rho < 1: over exp {o1[j1]:,.1f} (y = {pl[j1]:,}, rho = {rho[j1]:.5f}); "
              f"over binomial {o2[j2]:,.1f} (y = {pl[j2]:,})")

    def home_best(qi, centred, ngrid=4000):
        q = int(pl[qi])
        W = W_of(q)
        dq, th = math.exp(logd[qi]), theta[qi]
        if centred:
            hmax = min((W - 1) // 2, 499_999_999)
            h = np.unique(np.geomspace(q, hmax, ngrid).astype(np.int64))
            L = 2 * h + 1
            cnt = 2 * (1 + pi(h) - (qi + 1))
        else:
            L = np.unique(np.geomspace(q, min(W, 999_999_999), ngrid).astype(np.int64))
            cnt = 1 + pi(L) - (qi + 1)
        rho = cnt / (L * dq)
        o1 = L * dq * rate_poisson(rho) - th
        o2 = L * rate_binomial(cnt / L, dq) - th
        hi = rho > 1
        o1 = np.where(hi, o1, -np.inf)
        o2 = np.where(hi, o2, -np.inf)
        i1, i2 = int(np.argmax(o1)), int(np.argmax(o2))
        return (o1[i1], int(L[i1]), rho[i1]), (o2[i2], int(L[i2]), rho[i2])

    for centred, lo, hi, step in ((False, 20_000, 199_999, 20), (True, 5_000, 60_000, 10)):
        name = "centred" if centred else "one-sided"
        print(f"== A1: the {name} home window, the count above the mean ==")
        i_lo, i_hi = int(pi(lo)), int(pi(hi)) - 1
        both = [(i, home_best(i, centred)) for i in range(i_lo, i_hi + 1, step)]
        for form in (0, 1):
            fname = "exponential" if form == 0 else "binomial"
            coarse = [(i, v[form][0]) for i, v in both]
            signs = [v > 0 for _, v in coarse]
            changes = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
            firsts = [i for i, v in coarse if v > 0]
            if not firsts:
                print(f"  {fname} form: no q to {hi:,} above")
                continue
            i0 = firsts[0]
            least = None
            i = i0
            quiet = 0
            while i >= i_lo and quiet < 400:
                v = home_best(i, centred)[form]
                if v[0] > 0:
                    least, quiet = (int(pl[i]), v), 0
                else:
                    quiet += 1
                i -= 1
            qv, v = least
            print(f"  {fname} form: sign changes on the coarse grid {changes}; least prime q above: {qv:,} "
                  f"(margin {v[0]:,.1f} at L = {v[1]:,}, rho = {v[2]:.4f}); 400 primes below it not above")
        for q in (49_999, 139_999, 199_999):
            if q > hi:
                continue
            a, b = home_best(int(pi(q)) - 1, centred)
            print(f"  q = {q:,}: best over exp {a[0]:,.1f} at L = {a[1]:,} (rho {a[2]:.4f}); over binomial "
                  f"{b[0]:,.1f} at L = {b[1]:,} (rho {b[2]:.4f})")
        print(stamp())


# ---------------------------------------------------------------- A1Y: every y by sieve
def y_table(PS, q, cache, L=None):
    """rho(L, y), margins over the exponential and binomial forms at the best tilt, every prime y <= q."""
    L = W_of(q) if L is None else L
    pl = PS.upto(q)
    path = os.path.join(cache, f"s54_phi_{q}_{L}.npy")
    if os.path.exists(path):
        Phi = np.load(path)
    else:
        Phi = phi_all(L, pl)
        if L > 50_000_000:
            np.save(path, Phi)
    pf = pl.astype(np.float64)
    logd = np.cumsum(np.log1p(-1.0 / pf))
    theta = np.cumsum(np.log(pf))
    dq = math.exp(logd[-1])
    rho = Phi / (L * np.exp(logd))
    mean = Phi * np.exp(logd[-1] - logd)
    o1 = L * dq * rate_poisson(rho) - theta
    o2 = L * rate_binomial(mean / L, dq) - theta
    return pl, Phi, rho, o1, o2, logd, theta


def part_a1y(cache):
    PS = Primes(cache)
    print("== A1Y: every y <= q at L = W(q), Phi(L, y) by sieve ==")
    q = 49_999
    pl, Phi, rho, o1, o2, logd, theta = y_table(PS, q, cache)
    L = W_of(q)
    i = int(np.searchsorted(pl, 20_411))
    print(f"q = {q:,}, L = {L:,}: at y = 20,411 Phi = {int(Phi[i]):,}, rho = {rho[i]:.5f}, over exp {o1[i]:,.1f}, "
          f"over binomial {o2[i]:,.1f} (best tilt)")
    lowm = rho < 1
    j = int(np.argmin(rho))
    j1 = int(np.argmax(np.where(lowm, o1, -np.inf)))
    j2 = int(np.argmax(np.where(lowm, o2, -np.inf)))
    print(f"  least rho = {rho[j]:.5f} at y = {pl[j]:,} (y / sqrt L = {pl[j] / math.sqrt(L):.3f})")
    print(f"  best margin over exp {o1[j1]:,.1f} at y = {pl[j1]:,} (rho {rho[j1]:.5f}, Phi = {int(Phi[j1]):,}, "
          f"tilt z = rho); over binomial {o2[j2]:,.1f} at y = {pl[j2]:,} (rho {rho[j2]:.5f})")
    for yy in (2, 3, 5, 7, 101, 1_009, 5_003, 10_007, 12_007, 14_009, 15_013, 16_001, 18_013, 20_411, 25_013,
               30_011, 40_009, 49_999):
        k = int(np.searchsorted(pl, yy))
        print(f"    y = {pl[k]:>6,}: Phi = {int(Phi[k]):>11,}, rho = {rho[k]:.5f}, over exp {o1[k]:>12,.1f}")
    print(stamp())

    memo = {}

    def best(qq):
        if qq not in memo:
            pl_, Phi_, rho_, a, b, _, _ = y_table(PS, qq, cache)
            lw = rho_ < 1
            ia = int(np.argmax(np.where(lw, a, -np.inf)))
            ib = int(np.argmax(np.where(lw, b, -np.inf)))
            memo[qq] = ((a[ia], int(pl_[ia]), rho_[ia]), (b[ib], int(pl_[ib]), rho_[ib]))
        return memo[qq]

    allp = PS.upto(31_000)
    grid = [int(allp[np.searchsorted(allp, x) - 1]) for x in range(4_000, 31_000, 2_000)]
    print("  grid (q: best margin over exp, y, rho | over binomial, y):")
    for qq in grid:
        a, b = best(qq)
        print(f"    q = {qq:>6,}: {a[0]:>10,.1f} (y = {a[1]:,}, rho {a[2]:.4f}) | {b[0]:>10,.1f} (y = {b[1]:,})")
    print(stamp())
    for form, fname in ((0, "exponential"), (1, "binomial")):
        pos = [qq for qq in grid if best(qq)[form][0] > 0]
        neg = [qq for qq in grid if best(qq)[form][0] <= 0 and qq < pos[0]]
        lo, hi = int(np.searchsorted(allp, neg[-1])), int(np.searchsorted(allp, pos[0]))
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if best(int(allp[mid]))[form][0] > 0:
                hi = mid
            else:
                lo = mid
        least, i, quiet = hi, hi - 1, 0
        while i > 0 and quiet < 60:
            if best(int(allp[i]))[form][0] > 0:
                least, quiet = i, 0
            else:
                quiet += 1
            i -= 1
        qv = int(allp[least])
        v = best(qv)[form]
        above = sum(1 for k in range(least, least + 40) if best(int(allp[k]))[form][0] > 0)
        print(f"  {fname} form: least prime q with a break at L = W(q): {qv:,} (W = {W_of(qv):,}, margin "
              f"{v[0]:,.1f}, y = {v[1]:,}, rho = {v[2]:.5f}); 60 primes below it without; of the 40 primes "
              f"from it on {above} break {stamp()}")


# ---------------------------------------------------------------- A1H: the home window of a machine, any length
def home_low(PS, y, umax=2.45, stride=16):
    """Machine y, windows 1..L from its home: best margins of the count below the mean, L up to y^umax."""
    pl = PS.upto(y)
    Lmax = int(y ** umax)
    arr = np.ones(Lmax + 1, dtype=bool)
    arr[0] = False
    for p in pl:
        arr[int(p)::int(p)] = False
    arr[1] = True
    cs = np.cumsum(arr, dtype=np.int32)
    L = np.arange(int(y) * int(y), Lmax + 1, stride, dtype=np.int64)
    Phi = cs[L].astype(np.float64)
    pf = pl.astype(np.float64)
    d = math.exp(np.log1p(-1.0 / pf).sum())
    th = float(np.log(pf).sum())
    rho = Phi / (L * d)
    low = rho < 1
    o1 = np.where(low, L * d * rate_poisson(rho) - th, -np.inf)
    o2 = np.where(low, L * rate_binomial(Phi / L, d) - th, -np.inf)
    i1, i2 = int(np.argmax(o1)), int(np.argmax(o2))
    return (o1[i1], int(L[i1]), rho[i1]), (o2[i2], int(L[i2]), rho[i2])


def part_a1h(cache):
    PS = Primes(cache)
    print("== A1H: the machine y on its own home window 1..L, any L up to y^2.45 ==")
    allp = PS.upto(3_200)
    memo = {}

    def best(i):
        if i not in memo:
            memo[i] = home_low(PS, int(allp[i]))
        return memo[i]

    for yy in (1_009, 1_499, 1_999, 2_503, 2_999):
        i = int(np.searchsorted(allp, yy))
        a, b = best(i)
        print(f"  y = {allp[i]:,}: over exp {a[0]:,.1f} at L = {a[1]:,} (rho {a[2]:.4f}, u = "
              f"{math.log(a[1]) / math.log(allp[i]):.3f}); over binomial {b[0]:,.1f} at L = {b[1]:,} {stamp()}")
    for form, fname in ((0, "exponential"), (1, "binomial")):
        lo, hi = int(np.searchsorted(allp, 1_009)), int(np.searchsorted(allp, 2_999))
        assert best(lo)[form][0] <= 0 < best(hi)[form][0]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if best(mid)[form][0] > 0:
                hi = mid
            else:
                lo = mid
        least, i, quiet = hi, hi - 1, 0
        while i > 0 and quiet < 25:
            if best(i)[form][0] > 0:
                least, quiet = i, 0
            else:
                quiet += 1
            i -= 1
        v = best(least)[form]
        print(f"  {fname} form: least machine y broken by its own home window: {allp[least]:,} (margin "
              f"{v[0]:,.2f} at L = {v[1]:,}, rho = {v[2]:.5f}, W(y) = {W_of(int(allp[least])):,}); 25 primes below it "
              f"without {stamp()}")


def home_centred(PS, y, hmax, stride=16):
    """Machine y, the window -h..h about a multiple of P_y (2 Phi(h, y) fixed columns): best margins."""
    pl = PS.upto(y)
    arr = np.ones(hmax + 1, dtype=bool)
    arr[0] = False
    for p in pl:
        arr[int(p)::int(p)] = False
    cs = np.cumsum(arr, dtype=np.int32)
    del arr
    h = np.arange(int(y), hmax + 1, stride, dtype=np.int64)
    cnt = 2.0 * cs[h]
    del cs
    L = 2 * h + 1
    pf = pl.astype(np.float64)
    d = math.exp(np.log1p(-1.0 / pf).sum())
    th = float(np.log(pf).sum())
    rho = cnt / (L * d)
    e = L * d * rate_poisson(rho) - th
    b = L * rate_binomial(cnt / L, d) - th
    out = {}
    for side, mask in (("low", rho < 1), ("high", rho > 1)):
        for form, v in (("exp", e), ("bin", b)):
            w = np.where(mask, v, -np.inf)
            i = int(np.argmax(w))
            out[side, form] = (float(w[i]), int(L[i]), float(rho[i]))
    return out


def part_a1c(cache):
    PS = Primes(cache)
    print("== A1C: centred windows: the machine y on the window -h..h about its home, every h to 5 * 10^8 ==")
    allp = PS.upto(1_500)
    memo = {}

    def best(i):
        if i not in memo:
            y = int(allp[i])
            memo[i] = home_centred(PS, y, min(500_000_000, int(y ** 3.4)))
        return memo[i]

    for yy in (101, 307, 499, 701, 1_009, 1_321):
        i = int(np.searchsorted(allp, yy))
        o = best(i)
        print(f"  y = {yy:,}: " + "; ".join(
            f"{s} {f} {o[s, f][0]:,.1f} (L = {o[s, f][1]:,}, rho {o[s, f][2]:.5f}, u = "
            f"{math.log(o[s, f][1] / 2) / math.log(yy):.2f})" for s in ("low", "high") for f in ("exp", "bin")) + " " + stamp())
    for side in ("low", "high"):
        for form in ("exp", "bin"):
            lo, hi = int(np.searchsorted(allp, 101)), int(np.searchsorted(allp, 1_321))
            if not best(hi)[side, form][0] > 0:
                print(f"  {side} side, {form}: not broken at y = 1,321")
                continue
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if best(mid)[side, form][0] > 0:
                    hi = mid
                else:
                    lo = mid
            least, i, quiet = hi, hi - 1, 0
            while i > 0 and quiet < 12:
                if best(i)[side, form][0] > 0:
                    least, quiet = i, 0
                else:
                    quiet += 1
                i -= 1
            v = best(least)[side, form]
            print(f"  {side} side, {form} form: least machine y broken by a centred home window: {allp[least]:,} "
                  f"(margin {v[0]:,.2f} at L = {v[1]:,}, rho = {v[2]:.5f}); 12 primes below it without {stamp()}")

    print("== A1C: centred windows at L = W(q), every y <= q, the count below the mean ==")
    memo2 = {}

    def bestq(q):
        if q not in memo2:
            W = W_of(q)
            h = (W - 1) // 2
            pl = PS.upto(q)
            Phi = phi_all(h, pl)
            pf = pl.astype(np.float64)
            logd = np.cumsum(np.log1p(-1.0 / pf))
            theta = np.cumsum(np.log(pf))
            dq = math.exp(logd[-1])
            L = 2 * h + 1
            mean = 2.0 * Phi * np.exp(logd[-1] - logd)
            rho = mean / (L * dq)
            lw = rho < 1
            e = np.where(lw, L * dq * rate_poisson(rho) - theta, -np.inf)
            b = np.where(lw, L * rate_binomial(mean / L, dq) - theta, -np.inf)
            i, j = int(np.argmax(e)), int(np.argmax(b))
            memo2[q] = ((float(e[i]), int(pl[i]), float(rho[i])), (float(b[j]), int(pl[j]), float(rho[j])))
        return memo2[q]

    allq = PS.upto(12_000)
    for form, fname in ((0, "exponential"), (1, "binomial")):
        lo, hi = int(np.searchsorted(allq, 5_003)), int(np.searchsorted(allq, 10_289))
        assert bestq(int(allq[lo]))[form][0] <= 0 < bestq(int(allq[hi]))[form][0]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if bestq(int(allq[mid]))[form][0] > 0:
                hi = mid
            else:
                lo = mid
        least, i, quiet = hi, hi - 1, 0
        while i > 0 and quiet < 40:
            if bestq(int(allq[i]))[form][0] > 0:
                least, quiet = i, 0
            else:
                quiet += 1
            i -= 1
        qv = int(allq[least])
        v = bestq(qv)[form]
        print(f"  {fname} form: least prime q broken at L = W(q) by a centred window: {qv:,} (W = {W_of(qv):,}, "
              f"margin {v[0]:,.2f}, y = {v[1]:,}, rho = {v[2]:.5f}); 40 primes below it without {stamp()}")
    v = bestq(49_999) if False else None


def part_a1d(cache):
    """The high side of the centred home window: the least machine between 307 and 499; decimals."""
    PS = Primes(cache)
    print("== A1D: the centred home window, the count above the mean, lengths near 2 y^3.1 ==")
    allp = PS.upto(520)
    memo = {}

    def best(i):
        if i not in memo:
            y = int(allp[i])
            memo[i] = home_centred(PS, y, min(500_000_000, int(y ** 3.4)), stride=4)
        return memo[i]

    for form in ("exp", "bin"):
        lo, hi = int(np.searchsorted(allp, 307)), int(np.searchsorted(allp, 499))
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if best(mid)["high", form][0] > 0:
                hi = mid
            else:
                lo = mid
        least, i, quiet = hi, hi - 1, 0
        while i > 0 and quiet < 8:
            if best(i)["high", form][0] > 0:
                least, quiet = i, 0
            else:
                quiet += 1
            i -= 1
        v = best(least)["high", form]
        y = int(allp[least])
        print(f"  {form} form: least machine y broken: {y:,} (margin {v[0]:,.2f} at L = {v[1]:,}, rho = {v[2]:.6f}, "
              f"u = {math.log(v[1] / 2) / math.log(y):.3f}); 8 primes below it without {stamp()}")
        # the instance in 60-digit arithmetic
        L = v[1]
        h = (L - 1) // 2
        pl = PS.upto(y)
        cnt = 2 * int(phi_all(h, pl)[-1])
        d, th = dec_d(pl), dec_theta(pl)
        ph = Decimal(cnt) / L
        if form == "exp":
            z = ph / d
            bound = L * d * (z - 1)
        else:
            z = ph * (1 - d) / (d * (1 - ph))
            bound = L * (1 - d + d * z).ln()
        ex = -th + cnt * z.ln()
        print(f"    60 digits: count {cnt:,} on {L:,} columns, z = {z:.6f}: ln exhibit = {ex:.3f}, ln bound = "
              f"{bound:.3f}, above by {ex - bound:.3f}; P_y has {len(str(math.prod(int(p) for p in pl)))} digits")
    print("  centred windows at L = W(q), the least instances in 60-digit arithmetic")
    for q, y, form in ((8_017, 1_223, "exp"), (7_559, 1_153, "bin")):
        W = W_of(q)
        h = (W - 1) // 2
        L = 2 * h + 1
        pl = PS.upto(q)
        ny = int(PS.pi(y))
        Phi = int(phi_all(h, pl[:ny])[-1])
        dq, dy, th = dec_d(pl), dec_d(pl[:ny]), dec_theta(pl[:ny])
        mean = 2 * Phi * dq / dy
        ph = mean / L
        if form == "exp":
            z = ph / dq
            bound = -L * dq * (1 - z)
        else:
            z = ph * (1 - dq) / (dq * (1 - ph))
            bound = L * (1 - dq + dq * z).ln()
        ex = -th + mean * z.ln()
        print(f"    q = {q:,}, W = {W:,}, window of {L:,} columns about a multiple of P_y, y = {y:,}: fixed columns "
              f"{2 * Phi:,}, rho = {ph / dq:.6f}, z = {z:.6f}: above the {form} form by {ex - bound:.3f}")
    for y, L, form in ((809, 11_363_955, "exp"), (739, 8_736_007, "bin")):
        h = (L - 1) // 2
        pl = PS.upto(y)
        cnt = 2 * int(phi_all(h, pl)[-1])
        d, th = dec_d(pl), dec_theta(pl)
        ph = Decimal(cnt) / L
        if form == "exp":
            z = ph / d
            bound = -L * d * (1 - z)
        else:
            z = ph * (1 - d) / (d * (1 - ph))
            bound = L * (1 - d + d * z).ln()
        ex = -th + cnt * z.ln()
        print(f"    machine y = {y:,}, window of {L:,} columns about its home: count {cnt:,}, rho = {ph / d:.6f}, "
              f"z = {z:.6f}: above the {form} form by {ex - bound:.3f}")


def part_a1f(cache):
    """The length L = 4q: aligned windows of the machines y <= q, both windows."""
    PS = Primes(cache)
    print("== A1F: the length 4q (end of the first shared range of the top row) ==")
    for target in (1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000, 100_000_000):
        q = int(PS.pr[int(PS.pi(target)) - 1])
        L = 4 * q
        ymax = min(q, 200_000)                      # the families far above sqrt L have rho far from the dip
        pl = PS.upto(ymax)
        pf = pl.astype(np.float64)
        logd = np.cumsum(np.log1p(-1.0 / pf))
        theta = np.cumsum(np.log(pf))
        allq = PS.upto(q).astype(np.float64)
        ldq = float(np.log1p(-1.0 / allq).sum())
        dq = math.exp(ldq)
        res = []
        for name, hh, mult in (("one-sided", L, 1), ("centred", (L - 1) // 2, 2)):
            Phi = mult * phi_all(hh, pl)
            LL = L if mult == 1 else 2 * hh + 1
            mean = Phi * np.exp(ldq - logd)
            rho = mean / (LL * dq)
            lw = rho < 1
            e = np.where(lw, LL * dq * rate_poisson(rho) - theta, -np.inf)
            b = np.where(lw, LL * rate_binomial(mean / LL, dq) - theta, -np.inf)
            i, j = int(np.argmax(e)), int(np.argmax(b))
            res.append(f"{name}: over exp {e[i]:,.1f} (y = {pl[i]:,}, rho {rho[i]:.4f}), over binomial "
                       f"{b[j]:,.1f} (y = {pl[j]:,})")
        print(f"  q = {q:,}, L = 4q = {L:,}, d_q = {dq:.5f}: " + "; ".join(res) + " " + stamp())


def part_a1z(cache):
    """The least-q instances once more in 60-digit arithmetic."""
    PS = Primes(cache)
    print("== A1Z: the least instances in 60-digit arithmetic ==")
    for q, y, L, form in ((10_289, 2_153, None, 0), (9_677, 2_039, None, 1), (11_987, 2_633, None, 0),
                          (11_987, 2_671, None, 1), (49_999, 12_983, None, 0), (49_999, 13_003, None, 1)):
        L = W_of(q) if L is None else L
        pl = PS.upto(q)
        ny = int(PS.pi(y))
        Phi = int(phi_all(L, pl[:ny])[-1])
        dq, dy, th = dec_d(pl), dec_d(pl[:ny]), dec_theta(pl[:ny])
        mean = Phi * dq / dy
        if form == 0:
            z = mean / (L * dq)
            bound = -L * dq * (1 - z)
            name = "exp(-L d (1 - z))"
        else:
            ph = mean / L
            z = ph * (1 - dq) / (dq * (1 - ph))
            bound = L * (1 - dq + dq * z).ln()
            name = "(1 - d + d z)^L"
        ex = -th + mean * z.ln()
        print(f"  q = {q:,}, L = W = {L:,}, y = {y:,}: Phi = {Phi:,}, rho = {mean / (L * dq):.6f}, z = {z:.6f}: "
              f"ln exhibit = {ex:.3f}, ln {name} = {bound:.3f}, above by {ex - bound:.3f}")


# ---------------------------------------------------------------- A3
def part_a3(cache):
    PS = Primes(cache)
    print("== A3: the band factor in one tooth, rows to 4,999, home window 1..5,003^2 ==")
    Q1 = 5_003
    L = Q1 * Q1
    pl = PS.upto(4_999)
    Phi = phi_all(L, pl)
    prev = np.concatenate(([L], Phi[:-1]))
    fresh = prev - Phi
    idx = np.arange(1, len(pl) + 1)
    dead = 1 + PS.pi(np.minimum(pl * pl - 1, L)) - idx + 1         # n < p^2 open under the rows below p
    live = prev - dead
    t = np.log(pl) / math.log(Q1)
    print("  t band | rows | whole: sum fresh / sum(Phi(L, r-)/r) | live: sum(fresh - 1) / sum(N_live / r) | card (two teeth)")
    card = {0.50: "1.000", 0.62: "0.957", 0.68: "1.000", 0.72: "1.12", 0.77: "1.25", 0.82: "1.40", 0.87: "1.55",
            0.92: "1.72", 0.97: "1.87"}
    for c, w in ((0.30, 0.05), (0.40, 0.05), (0.50, 0.05), (0.57, 0.02), (0.62, 0.025), (0.68, 0.025),
                 (0.72, 0.025), (0.77, 0.025), (0.82, 0.025), (0.87, 0.025), (0.92, 0.025), (0.97, 0.025)):
        m = (t >= c - w) & (t < c + w)
        if not m.any():
            continue
        whole = fresh[m].sum() / (prev[m] / pl[m]).sum()
        lv = (fresh[m] - 1).sum() / (live[m] / pl[m]).sum()
        print(f"  {c:.2f} +- {w} | {int(m.sum()):>4} | {whole:.4f} | {lv:.4f} | {card.get(c, '')}")
    pf = pl.astype(np.float64)
    rho = Phi / (L * np.exp(np.cumsum(np.log1p(-1.0 / pf))))
    j = int(np.argmin(rho))
    print(f"  rho(L, y): least {rho[j]:.5f} at y = {pl[j]:,} (t = {t[j]:.3f}); at y = 4,999: {rho[-1]:.5f}")
    beta = pl * fresh / prev
    step = (1 - beta / pl) / (1 - 1 / pl)
    rr = np.concatenate(([1.0], rho[:-1])) * step
    print(f"  the step rho(L, r) = rho(L, r-) (1 - beta/r)/(1 - 1/r): largest difference {np.abs(rr - rho).max():.2e}")


# ---------------------------------------------------------------- A5
def walk(rows, cache, K=128):
    """h1[g] = the gaps of one period, h2[g1, g2] = the pairs of neighbouring gaps (one tooth)."""
    path = os.path.join(cache, "s54_w_" + "-".join(map(str, rows)) + ".npz")
    if os.path.exists(path):
        f = np.load(path)
        return math.prod(rows), f["h1"], f["h2"]
    P = math.prod(rows)
    if rows == [2]:                                 # one opening in the period: the gap 2 and the pair (2, 2)
        h1 = np.zeros(K, dtype=np.int64)
        h2 = np.zeros((K, K), dtype=np.int64)
        h1[2] = 1
        h2[2, 2] = 1
        return P, h1, h2
    base = [p for p in rows if p <= 13]
    extra = [p for p in rows if p > 13]
    Pb = math.prod(base)
    _, pat = s52.open_array(base, 1)
    reps = min(max(1, 30_030_000 // Pb), P // Pb)
    chunk = Pb * reps
    big = np.tile(pat, reps)
    h1 = np.zeros(K, dtype=np.int64)
    h2 = np.zeros(K * K, dtype=np.int64)
    tail = np.zeros(0, dtype=np.int64)
    first = None
    a = 0
    while a < P:
        b = min(P, a + chunk)
        arr = big[:b - a].copy()
        for p in extra:
            arr[(-a) % p::p] = False
        idx = np.flatnonzero(arr) + a
        if first is None:
            first = idx[:2].copy()
        pos = np.concatenate((tail, idx))
        g = np.diff(pos)
        assert g.max() < K
        h1 += np.bincount(g[1:] if len(tail) else g, minlength=K)
        h2 += np.bincount(g[:-1] * K + g[1:], minlength=K * K)
        tail = pos[-2:].copy()
        a = b
    g = np.diff(np.array([tail[0], tail[1], first[0] + P, first[1] + P]))
    h1[g[1]] += 1
    h2[g[0] * K + g[1]] += 1
    h2[g[1] * K + g[2]] += 1
    h2 = h2.reshape(K, K)
    np.savez(path, h1=h1, h2=h2)
    return P, h1, h2


def N_list(h1):
    """N(L) for L = 0..max gap (N(L) = sum over the gaps of max(0, g - L))."""
    gs = [(g, int(c)) for g, c in enumerate(h1) if c]
    return [sum(c * (g - L) for g, c in gs if g > L) for L in range(gs[-1][0] + 1)]


def merge(h1, h2, r):
    K = len(h1)
    out = (r - 2) * h1.astype(object)
    for g1 in range(K):
        for g2 in range(K - g1):
            if h2[g1, g2]:
                out[g1 + g2] += int(h2[g1, g2])
    return out


def step_report(name, P, A, h1):
    N = N_list(h1)
    assert N[0] == P and N[1] == P - A
    bad = [L for L in range(len(N) - 1) if N[L + 1] * P > N[L] * (P - A)]
    rat = [(Fraction(N[L + 1] * P, N[L] * (P - A)), L) for L in range(1, len(N) - 1) if N[L] > 0]
    top = max(rat)
    print(f"  {name}: longest gap {len(N) - 1}; NC exceptions at L = {bad}; N(L+1)/((1 - d) N(L)) largest "
          f"{float(top[0]):.4f} at L = {top[1]}; at L = 2: {float(dict((l, v) for v, l in rat)[2]):.4f}")


def part_a5(cache):
    print("== A5: gap tables, the merge law, the step law ==")
    tabs = {}
    for n in range(1, 11):
        rows = ROWS[:n]
        P, h1, h2 = walk(rows, cache)
        A = math.prod(p - 1 for p in rows)
        assert int(h1.sum()) == A and sum(g * int(c) for g, c in enumerate(h1)) == P
        assert (h2.sum(axis=1) == h1).all() and (h2.sum(axis=0) == h1).all()
        tabs[n] = (P, A, h1, h2)
        topg = [(g, int(c)) for g, c in enumerate(h1) if c][-2:]
        print(f"  2..{rows[-1]}: period {P:,}, gaps {A:,}, top of the table {topg} {stamp()}")
    for n in (4, 6, 7, 8, 9):
        P, A, h1, h2 = tabs[n]
        r = ROWS[n]
        mult = [g for g in range(2 * r, len(h1), 2 * r) if h1[g]]
        pred = merge(h1, h2, r)
        diff = sum(1 for g in range(len(h1)) if int(pred[g]) != int(tabs[n + 1][2][g]))
        print(f"  case (2..{ROWS[n - 1]}, {r}): gaps of M that are multiples of r: {mult}; merged table against the "
              f"direct one: {diff} differences")
    P, A, h1, h2 = tabs[10]
    r = 31
    h31 = merge(h1, h2, r)
    P31, A31 = P * r, A * (r - 1)
    assert sum(int(c) for c in h31) == A31 and sum(g * int(c) for g, c in enumerate(h31)) == P31
    print(f"  2..31 from the neighbouring gaps of 2..29: period {P31:,}, gaps {A31:,}, top of the table "
          f"{[(g, int(c)) for g, c in enumerate(h31) if c][-7:]}")
    for n in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        P, A, h1, _ = tabs[n]
        step_report(f"2..{ROWS[n - 1]}", P, A, h1)
    step_report("2..31", P31, A31, h31)


# ---------------------------------------------------------------- D_k
LM = {1: 110, 2: 110, 3: 110, 4: 212, 5: 401, 6: 301, 7: 201, 8: 180, 9: 180}


def Hn(n, cache):
    return s53.dist(ROWS[:n], 1, LM[n], cache)


def DD(H, L, P, A):
    """D_k P^2 for k = 0..L."""
    c = [int(x) for x in H[L, :L + 1]]
    c1 = [int(x) for x in H[L + 1, :L + 2]]
    out = []
    C = C1 = Y = 0
    for k in range(L + 1):
        C += c[k]
        C1 += c1[k]
        Y += C - C1
        out.append(P * Y - A * C)
    assert out[-1] == 0
    return out


def tilt_exceptions(H, P, A, Lmax, zden=20, jmax=40):
    """(L, j) with P I_(L+1)(j) > (zden (P - A) + A j) I_L(j), I_L(j) = sum c_k j^k zden^(L-k)."""
    zp = [zden ** i for i in range(Lmax + 3)]

    def I(L, j):
        v = 0
        for k in range(L, -1, -1):
            v = v * j + int(H[L, k]) * zp[L - k]
        return v

    out = []
    prev = [I(1, j) for j in range(jmax + 1)]
    for L in range(1, Lmax + 1):
        nxt = [I(L + 1, j) for j in range(jmax + 1)]
        for j in range(jmax + 1):
            if P * nxt[j] > (zden * (P - A) + A * j) * prev[j]:
                out.append((L, j))
        prev = nxt
    return out


def part_a6(cache):
    print("== A6: the recursion of D through an easy row ==")
    tot = 0
    for M, r in (([2, 3, 5], 23), ([2, 3, 5, 7], 29), ([2, 3], 13), ([2, 3, 5, 7], 11)):
        R = sorted(M + [r])
        P, A = s53.PA(M, 1)
        HM = s53.dist(M, 1, 2 * r + 1, cache)
        HR = s53.dist(R, 1, 2 * r + 1, cache)
        cells = diff = 0
        past = 0
        for L in range(1, 2 * r + 1):
            dm = DD(HM, L, P, A) + [0, 0]
            dr = DD(HR, L, P * r, A * (r - 1))
            cm = [int(x) for x in HM[L, :L + 1]] + [0, 0]
            for k in range(L):
                f = r * (r - k - 2) * dm[k] + (k + 1) * r * dm[k + 1] + A * (k + 1) * cm[k + 1]
                if L + 1 <= 2 * r:
                    cells += 1
                    diff += f != dr[k]
                else:
                    past += f != dr[k]
        tot += cells
        print(f"  case ({M}, {r}): {cells} cells (L + 1 <= {2 * r}, k = 0..L-1), differences {diff}; at "
              f"L = {2 * r}: {past} cells differ")
    print(f"  cells in all: {tot}")

    print("== A6: DK, D_k >= 0 at every k ==")
    for n, Lmax in ((2, 6), (3, 30), (4, 210), (5, 400), (6, 300), (7, 200), (8, 120), (9, 60), (8, 179), (9, 179)):
        rows = ROWS[:n]
        P, A = s53.PA(rows, 1)
        H = Hn(n, cache)
        bad = []
        cells = 0
        for L in range(1, Lmax + 1):
            d = DD(H, L, P, A)
            cells += L
            bad += [(L, k) for k in range(L) if d[k] < 0]
        print(f"  2..{rows[-1]}, L <= {Lmax}: {cells} cells, {len(bad)} below zero: {bad[:20]}")

    print("== A6: NC at a tilt, G_(L+1)(z) <= (1 - d + d z) G_L(z), z = j/20, j = 0..40 ==")
    for n, Lmax in ((3, 60), (4, 210), (5, 400), (6, 300)):
        rows = ROWS[:n]
        P, A = s53.PA(rows, 1)
        ex = tilt_exceptions(Hn(n, cache), P, A, Lmax)
        print(f"  2..{rows[-1]}, L <= {Lmax}: {Lmax * 41} cells, {len(ex)} exceptions: {ex[:14]} {stamp()}")


# ---------------------------------------------------------------- B2
def part_b2(cache):
    print("== B2: the chain of the step law, exact fractions ==")
    Hs = {n: Hn(n, cache) for n in range(1, 10)}
    for nq in range(3, 10):
        q = ROWS[nq - 1]
        Pq, Aq = s53.PA(ROWS[:nq], 1)
        dq = Fraction(Aq, Pq)
        Ls = 1
        while Pq * (Pq - Aq) ** Ls >= Pq ** Ls:
            Ls += 1
        cells = neg = ind_bad = mono_bad = idbad = zero = 0
        least = (Fraction(10), None)
        gprev = None
        dprev = None
        for n in range(1, nq + 1):
            rows = ROWS[:n]
            P, A = s53.PA(rows, 1)
            z = 1 - dq / Fraction(A, P)
            zn, zd = z.numerator, z.denominator
            H = Hs[n]
            g = [None] * (Ls + 2)
            for L in range(1, Ls + 2):
                acc, w = 0, 1                           # sum c_k zn^k zd^(L-k)
                for k in range(L, -1, -1):
                    acc = acc * zn + int(H[L, k]) * w
                    w *= zd
                g[L] = Fraction(acc, P * zd ** L)
            delta = [None] * (Ls + 1)
            for L in range(1, Ls + 1):
                delta[L] = (1 - dq) * g[L] - g[L + 1]
                dk = DD(H, L, P, A)
                acc, w = 0, 1
                for k in range(L, -1, -1):
                    acc = acc * zn + dk[k] * w
                    w *= zd
                idbad += delta[L] != (1 - z) ** 2 * Fraction(acc, P * P * zd ** L)
                if n >= 2:
                    cells += 1
                    neg += delta[L] < 0
                    ind_bad += g[L] > gprev[L]
                    mono_bad += delta[L] < dprev[L]
                    zero += delta[L] == 0
                    if g[L] > 0 and delta[L] != 0:
                        rel = delta[L] / ((1 - dq) * g[L])
                        if rel < least[0]:
                            least = (rel, (rows[-1], L))
            if n == 1:
                for L in range(1, Ls + 1):
                    want = dq * dq * z ** ((L - 1) // 2) if L % 2 else 0
                    idbad += delta[L] != want
            gprev, dprev = g, delta
        print(f"  top {q}: L* = {Ls}; cells (rows 3..{q}, L <= L*) {cells}; identity differences {idbad}; "
              f"Delta_r < 0 at {neg}; g_r > g_(r-) at {ind_bad}; Delta_r < Delta_(r-) at {mono_bad}; Delta_r = 0 at {zero}; "
              f"least Delta_r / ((1 - d_q) g_r) above zero = {float(least[0]):.5f} at (r, L) = {least[1]} {stamp()}")


# ---------------------------------------------------------------- B3
def part_b3(cache):
    print("== B3: DK on the machine of the rows 2 and p <= L/2, L <= 57 ==")
    Hs = {n: Hn(n, cache) for n in range(1, 10)}
    cells = bad = 0
    used = {}
    for L in range(1, 58):
        n = max(1, sum(1 for p in ROWS[:9] if 2 * p <= L))
        rows = ROWS[:n]
        P, A = s53.PA(rows, 1)
        d = DD(Hs[n], L, P, A)
        cells += L
        bad += sum(1 for k in range(L) if d[k] < 0)
        used.setdefault(rows[-1], []).append(L)
    print("  base machine by length: " + "; ".join(f"2..{q}: L = {v[0]}..{v[-1]}" for q, v in used.items()))
    print(f"  cells {cells}, D_k < 0 at {bad}")
    print("== B3: NC on the machines 2..2 to 2..23 at every L (gap tables) ==")
    for n in range(1, 10):
        rows = ROWS[:n]
        P, h1, _ = walk(rows, cache)
        A = math.prod(p - 1 for p in rows)
        N = N_list(h1)
        badL = [L for L in range(len(N) - 1) if N[L + 1] * P > N[L] * (P - A)]
        print(f"  2..{rows[-1]}: N(L) > 0 for L <= {len(N) - 2}; NC exceptions {badL}")


# ---------------------------------------------------------------- the gate on the chain
def part_t(cache):
    PS = Primes(cache)
    q = 49_999
    pl = PS.upto(q)
    n = len(pl)
    pf = pl.astype(np.float64)
    logd = np.cumsum(np.log1p(-1.0 / pf))
    theta = np.cumsum(np.log(pf))
    dq = math.exp(logd[-1])
    dq_dec, th_dec = dec_d(pl), dec_theta(pl)
    Ls = int(th_dec / -(1 - dq_dec).ln()) + 1
    assert th_dec + Ls * (1 - dq_dec).ln() < 0 <= th_dec + (Ls - 1) * (1 - dq_dec).ln()
    print("== T: the gate on the chain, top 49,999 ==")
    print(f"  d_q = {dq_dec:.13f}, theta(q) = {th_dec:.4f}, L* = {Ls:,}, W = {W_of(q):,}")
    lz = np.empty(n)                                   # ln(1 / z_r)
    zr = 1 - np.exp(logd[-1] - logd)
    lz[:-1] = -np.log(zr[:-1])
    lz[-1] = np.inf
    thr = np.empty(n)
    thr[:-1] = (1 - zr[:-1]) / lz[:-1]
    thr[-1] = 0.0
    for L in (W_of(q), Ls):
        pl_, Phi, rho, o1, o2, _, _ = y_table(PS, q, cache, L)
        bound = L * math.log1p(-dq)
        colmin = np.full(n, np.inf)
        colarg = np.zeros(n, dtype=np.int64)
        rowmin = np.full(n, np.inf)
        rowarg = np.zeros(n, dtype=np.int64)
        broken = 0
        for i in range(1, n - 1):                      # rows r = 3 .. the prime below q
            m = theta[:i + 1] + Phi[:i + 1] * np.exp(logd[i] - logd[:i + 1]) * lz[i] + bound
            broken += int((m < 0).sum())
            j = int(np.argmin(m))
            rowmin[i], rowarg[i] = m[j], j
            upd = m < colmin[:i + 1]
            colmin[:i + 1][upd] = m[upd]
            colarg[:i + 1][upd] = i
        i0 = int(np.argmin(rowmin))
        offdiag = int((colarg[1:n - 1] != np.arange(1, n - 1)).sum())
        pm = np.minimum.accumulate(rho)
        pa = np.array([int(np.argmin(rho[:i + 1])) for i in range(n)])
        gap = pm - thr
        g0 = 1 + int(np.argmin(gap[1:n - 1]))
        cells = sum(i + 1 for i in range(1, n - 1))
        print(f"  L = {L:,}: cells {cells:,} (rows 3..{pl[n - 2]:,}, every prime y <= r); broken {broken}")
        print(f"    least margin {rowmin[i0]:,.2f} at r = {pl[i0]:,}, y = {pl[rowarg[i0]]:,} "
              f"(z_r = {zr[i0]:.6f}, rho = {rho[rowarg[i0]]:.6f}); margin against exp(-L d_q) there "
              f"{rowmin[i0] - bound - L * dq:,.2f}")
        print(f"    columns y in 3..{pl[n - 2]:,} whose least margin is off the diagonal r = y: {offdiag}")
        print(f"    least gap rho - (1 - z)/ln(1/z) = {gap[g0]:.5f} at r = {pl[g0]:,}, y = {pl[pa[g0]]:,}; rows with "
              f"least gap below 0.1: {[int(pl[i]) for i in range(1, n - 1) if gap[i] < 0.1]}")
        for rr in (3, 5, 7, 11, 101, 1_009, 10_007, 20_411, 40_009):
            i = int(np.searchsorted(pl, rr))
            print(f"      r = {rr:>6,}: z_r = {zr[i]:.5f}, (1 - z)/ln(1/z) = {thr[i]:.5f}, least rho over y <= r "
                  f"{pm[i]:.5f} (y = {pl[pa[i]]:,}), least margin {rowmin[i]:,.1f} at y = {pl[rowarg[i]]:,}")
        j = int(np.argmin(rho))
        print(f"    rho(L, y): least {rho[j]:.5f} at y = {pl[j]:,}; diagonal margin least over y >= 3: "
              f"{np.min(colmin[1:n - 1]):,.2f}")
        # the least cell again in 60-digit arithmetic
        i, j = i0, int(rowarg[i0])
        dr, dy = dec_d(pl[:i + 1]), dec_d(pl[:j + 1])
        mdec = dec_theta(pl[:j + 1]) + int(Phi[j]) * (dr / dy) * (-(1 - dq_dec / dr).ln()) + L * (1 - dq_dec).ln()
        print(f"    the least cell in 60-digit arithmetic: {mdec:.4f} {stamp()}")
        if L == W_of(q):
            print("    the audit: the chain from a tilt z at the top, binomial form (1 - d_q (1 - z))^L on the machine r")
            for ztop in (0.5, 0.8, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
                e = 1 - ztop
                bnd = L * math.log1p(-e * dq)
                lzeta = np.log1p(-e * np.exp(logd[-1] - logd))          # ln zeta_r
                diag = -theta + Phi * lzeta - bnd                        # family y = r on the machine r
                br = np.flatnonzero(diag > 0)
                if len(br) == 0:
                    print(f"      z = {ztop}: no machine r broken by its home window")
                    continue
                lo = int(br[0])
                best = int(np.argmax(diag))
                print(f"      z = {ztop}: machines r broken by their own home window: {len(br)}, from r = "
                      f"{pl[lo]:,} to {pl[int(br[-1])]:,}; largest excess {diag[best]:,.1f} at r = {pl[best]:,}; "
                      f"at the top (family y = {pl[best]:,} on the machine q) "
                      f"{-theta[best] + Phi[best] * math.exp(logd[-1] - logd[best]) * math.log(ztop) - bnd:,.1f}")


def part_t2(cache):
    """The gate on the chain with the centred window."""
    PS = Primes(cache)
    q = 49_999
    pl = PS.upto(q)
    n = len(pl)
    pf = pl.astype(np.float64)
    logd = np.cumsum(np.log1p(-1.0 / pf))
    theta = np.cumsum(np.log(pf))
    dq = math.exp(logd[-1])
    zr = 1 - np.exp(logd[-1] - logd)
    lz = np.full(n, np.inf)
    lz[:-1] = -np.log(zr[:-1])
    print("== T2: the gate on the chain, centred windows, top 49,999 ==")
    for Lfull in (W_of(q), 933_651):
        h = (Lfull - 1) // 2
        L = 2 * h + 1
        Phi = 2 * phi_all(h, pl)
        rho = Phi / (L * np.exp(logd))
        bound = L * math.log1p(-dq)
        broken = 0
        best = (np.inf, None)
        for i in range(1, n - 1):
            m = theta[:i + 1] + Phi[:i + 1] * np.exp(logd[i] - logd[:i + 1]) * lz[i] + bound
            broken += int((m < 0).sum())
            j = int(np.argmin(m))
            if m[j] < best[0]:
                best = (float(m[j]), (int(pl[i]), int(pl[j])))
        diag = theta[1:n - 1] + Phi[1:n - 1] * lz[1:n - 1] + bound
        j = int(np.argmin(rho))
        print(f"  L = {L:,} (h = {h:,}): broken {broken}; least margin {best[0]:,.2f} at (r, y) = {best[1]}; least "
              f"diagonal margin {diag.min():,.2f}; least rho {rho[j]:.5f} at y = {pl[j]:,} {stamp()}")


def part_t3(cache):
    """Chain cells at lengths other than L*: the row y on its centred home window, tops by d_q alone."""
    PS = Primes(cache)
    EG = 0.5772156649015329
    print("== T3: the chain cell (r = y, z_y, L) at lengths to 10^9, tops with d_q = exp(-gamma)/ln q ==")
    lnqs = np.arange(30.0, 400.5, 1.0)
    dqs = math.exp(-EG) / lnqs
    best = np.full(len(lnqs), np.inf)                 # least margin over the cells, per top
    cell = [None] * len(lnqs)
    for target in (1_500, 2_500, 4_000, 6_000, 9_000, 13_000, 20_000, 30_000, 45_000, 65_000):
        y = int(PS.pr[int(PS.pi(target)) - 1])
        pl = PS.upto(y)
        hmax = 500_000_000
        arr = np.ones(hmax + 1, dtype=bool)
        arr[0] = False
        for p in pl:
            arr[int(p)::int(p)] = False
        cs = np.cumsum(arr, dtype=np.int32)
        del arr
        h = np.unique(np.geomspace(max(y, 10_000), hmax, 6000).astype(np.int64))
        C = 2.0 * cs[h]
        del cs
        L = (2 * h + 1).astype(np.float64)
        pf = pl.astype(np.float64)
        dy = math.exp(np.log1p(-1.0 / pf).sum())
        th = float(np.log(pf).sum())
        rho = C / (L * dy)
        for i, dq in enumerate(dqs):
            if dq >= dy:
                continue
            m = th + C * (-math.log1p(-dq / dy)) + L * math.log1p(-dq)
            j = int(np.argmin(m))
            if m[j] < best[i]:
                best[i] = float(m[j])
                cell[i] = (y, int(2 * h[j] + 1), float(rho[j]), dq / dy)
        k = int(np.argmin(rho))
        print(f"  y = {y:,}: least rho {rho[k]:.5f} at L = {int(2 * h[k] + 1):,} {stamp()}")
    br = np.flatnonzero(best < 0)
    if len(br) == 0:
        print("  no top on the grid with a broken cell")
        return
    print(f"  tops with a broken cell: ln q from {lnqs[br[0]]:.0f} to {lnqs[br[-1]]:.0f} on the grid 30..400")
    for i in list(br[:3]) + [int(br[len(br) // 2]), int(br[-1])]:
        y, L, r, a = cell[i]
        print(f"    ln q = {lnqs[i]:.0f} (d_q = {dqs[i]:.6f}): least margin {best[i]:,.1f} at y = {y:,}, L = {L:,}, "
              f"rho = {r:.5f}, a = d_q/d_y = {a:.4f}, z_y = {1 - a:.4f}")
    i = int(br[0]) - 1
    if i >= 0 and cell[i] is not None:
        print(f"    ln q = {lnqs[i]:.0f}: least margin {best[i]:,.1f} (not broken)")


EG = 0.5772156649015329


def mertens_low(lnx):
    """Lower bound of the product of (1 - 1/p), p <= x (x >= 285)."""
    return math.exp(-EG) / lnx * (1 - 1 / (2 * lnx * lnx))


def mertens_high(lnx):
    return math.exp(-EG) / lnx * (1 + 1 / (2 * lnx * lnx))


def z0_margin(th, C, L, dy, dm, m, dq, T=4.0e6):
    """ln of the proved lower bound of N(L)/P minus L ln(1 - d_q) (tail dropped: it is below exp(-T) of the main term)."""
    s = ((math.e - 1) * C + T) / m
    x = dq / dm * np.exp(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        main = C * (dm / dy) * np.log1p(-x)
    return np.where(x < 1, -th + main - L * math.log1p(-dq), -np.inf)


def part_z0(cache):
    PS = Primes(cache)
    print("== Z0: the aligned class at z = 0: the proved lower bound of N(L)/P against (1 - d_q)^L ==")
    pr = PS.pr
    cumlog = np.cumsum(np.log1p(-1.0 / pr.astype(np.float64)))          # ln d at each prime to 10^9
    lnqs = np.arange(60.0, 800.5, 4.0)
    Ks = np.array([2, 4, 8, 16, 32, 64, 128, 256], dtype=np.float64)
    best = np.full(len(lnqs), -np.inf)
    cell = [None] * len(lnqs)
    for target in (4_000, 6_000, 9_000, 13_000, 20_000, 30_000):
        y = int(pr[int(PS.pi(target)) - 1])
        pl = PS.upto(y)
        hmax = 500_000_000
        arr = np.ones(hmax + 1, dtype=bool)
        arr[0] = False
        for p in pl:
            arr[int(p)::int(p)] = False
        cs = np.cumsum(arr, dtype=np.int32)
        del arr
        h = np.unique(np.geomspace(1_000_000, hmax, 500).astype(np.int64))
        C = 2.0 * cs[h]
        del cs
        L = (2 * h + 1).astype(np.float64)
        pf = pl.astype(np.float64)
        dy = math.exp(np.log1p(-1.0 / pf).sum())
        th = float(np.log(pf).sum())
        for K in Ks:
            m = K * 2 * h
            lnm = np.log(m)
            exact = m <= 1.0e9
            dm = np.where(exact, np.exp(cumlog[np.minimum(PS.pi(np.minimum(m, 1.0e9).astype(np.int64)) - 1,
                                                          len(pr) - 1)]), mertens_low(lnm))
            for i, lq in enumerate(lnqs):
                dq = math.exp(-EG) / lq
                mg = z0_margin(th, C, L, dy, dm, m, dq)
                mg = np.where(lnm < lq, mg, -np.inf)
                j = int(np.argmax(mg))
                if mg[j] > best[i]:
                    best[i] = float(mg[j])
                    cell[i] = (y, int(h[j]), int(K), float(C[j]), float(dm[j]), dy, th)
        print(f"  y = {y:,} done {stamp()}")
    pos = np.flatnonzero(best > 0)
    if len(pos) == 0:
        print("  no top on the grid with a positive margin; largest margin", best.max())
        return
    print(f"  tops with a positive margin: ln q from {lnqs[pos[0]]:.0f} to {lnqs[pos[-1]]:.0f} (grid 60..800 by 4)")
    top = int(np.argmax(best))
    for i in sorted(set([int(pos[0]), int(pos[0]) + 1, top, int(pos[-1])])):
        y, hh, K, Cc, dm, dy, th = cell[i]
        print(f"    ln q = {lnqs[i]:.0f}: margin {best[i]:,.0f} at y = {y:,}, h = {hh:,} (L = {2 * hh + 1:,}), "
              f"m = {K} * 2h, C = {Cc:,.0f}")
    # the instance at the largest margin: every prime q with ln q within 1 of the grid value
    i = top
    y, hh, K, Cc, dm, dy, th = cell[i]
    L = 2 * hh + 1
    m = K * 2 * hh
    lo = [float(z0_margin(th, Cc, L, dy, dm, m, f(lq))) for lq in (lnqs[i] - 1, lnqs[i] + 1)
          for f in (mertens_low, mertens_high)]
    s = ((math.e - 1) * Cc + 4.0e6) / m
    ind = -th + Cc * math.log1p(-(math.exp(-EG) / lnqs[i]) / dy) - L * math.log1p(-math.exp(-EG) / lnqs[i])
    print(f"  instance: y = {y:,}, theta(y) = {th:,.2f}, d_y = {dy:.8f}, h = {hh:,}, L = {L:,}, C = {Cc:,.0f}, "
          f"m = {m:,}, d_m >= {dm:.8f}, s = {s:.6f}")
    print(f"    every prime q with {lnqs[i] - 1:.0f} <= ln q <= {lnqs[i] + 1:.0f}: least margin over the four "
          f"corners of d_q: {min(lo):,.0f}; the gate margin (independent reading) at the centre: {ind:,.0f}")
    print(f"    ln of the bound (1 - d_q)^L at the centre: {L * math.log1p(-math.exp(-EG) / lnqs[i]):,.0f}; "
          f"L*(q) is about exp({lnqs[i] + math.log(lnqs[i]) + EG:.1f})")


def part_z1(cache):
    """The instance of Z0 in 60-digit arithmetic."""
    PS = Primes(cache)
    print("== Z1: the instance at z = 0 in 60-digit arithmetic ==")
    y, h = 12_983, 500_000_000
    pl = PS.upto(y)
    C = 2 * int(phi_all(h, pl)[-1])
    L = 2 * h + 1
    dy, th = dec_d(pl), dec_theta(pl)
    eg = Decimal("0.577215664901532860606512090082402431042159335939923598805767")
    e1 = Decimal(1).exp() - 1
    for K in (32, 64, 128):
        m = K * 2 * h
        lnm = Decimal(m).ln()
        dm = (-eg).exp() / lnm * (1 - 1 / (2 * lnm * lnm))            # lower bound of d_m
        s = (e1 * C + Decimal(4_000_000)) / m
        row = []
        for lq in (231, 233, 339, 341, 499, 501):
            lq = Decimal(lq)
            vals = []
            for sign in (-1, 1):
                dq = (-eg).exp() / lq * (1 + sign / (2 * lq * lq))
                x = dq / dm * s.exp()
                main = C * (dm / dy) * (1 - x).ln()
                vals.append(-th + main - L * (1 - dq).ln())
            row.append(f"ln q = {lq}: {min(vals):,.0f}")
        print(f"  m = {K} * 2h = {m:,}: d_m >= {dm:.10f}, s = {s:.8f}; least margin at the two ends of d_q: " + "; ".join(row))
    print(f"  y = {y:,}: theta(y) = {th:.4f}, d_y = {dy:.12f}; h = {h:,}, L = {L:,}, C = 2 Phi(h, y) = {C:,}, "
          f"C / (L d_y) = {C / (L * dy):.6f}")
    lq = Decimal(340)
    dq = (-eg).exp() / lq
    print(f"  ln q = 340: d_q about {dq:.10f}; ln (1 - d_q)^L = {L * (1 - dq).ln():,.1f}; "
          f"-theta(y) + C ln(1 - d_q/d_y) = {-th + C * (1 - dq / dy).ln():,.1f} (independent reading)")


if __name__ == "__main__":
    part = sys.argv[1]
    cache = sys.argv[2]
    {"SIEVE": part_sieve, "A1": part_a1, "A1Y": part_a1y, "A1H": part_a1h, "A1C": part_a1c, "A1D": part_a1d, "A1F": part_a1f, "A1Z": part_a1z, "A3": part_a3, "A5": part_a5, "A6": part_a6,
     "B2": part_b2, "B3": part_b3, "T": part_t, "T2": part_t2, "T3": part_t3, "Z0": part_z0, "Z1": part_z1}[part](cache)
