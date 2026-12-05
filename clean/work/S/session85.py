"""Session 85 checks (seconds): the owner's F2/F3 gates and the leg-link test.

For each set of columns, compare the real column sign sum with two baselines built from the same members:
  shift: left member of column n paired with the right member of column n + k (same size, legs decoupled),
  shift-coprime: the same, keeping only pairs with no common prime (the strike rule restored).
"""
import numpy as np


def omega_sieve(M):
    om = np.zeros(M + 1, dtype=np.int8)
    lpf = np.zeros(M + 1, dtype=np.int64)  # least prime factor
    isp = np.ones(M + 1, dtype=bool); isp[:2] = False
    for p in range(2, int(M ** 0.5) + 1):
        if isp[p]:
            isp[p * p::p] = False
    for p in np.nonzero(isp)[0]:
        p = int(p)
        sub = lpf[p::p]; sub[sub == 0] = p
        pk = p
        while pk <= M:
            om[pk::pk] += 1
            pk *= p
    return om, lpf


def shift_baseline(Lm, Rm, ks, lam, lpf_ok_pairs=None):
    tot = tot_c = cnt = cnt_c = 0
    for k in ks:
        a, b = Lm[:-k], Rm[k:]
        s = lam[a] * lam[b]
        g = np.gcd(a, b) == 1
        tot += s.sum(); cnt += len(s)
        tot_c += s[g].sum(); cnt_c += g.sum()
    return tot / cnt, tot_c / cnt_c


M = 1009 ** 2 + 10
om, lpf = omega_sieve(M)
lam = np.where(om % 2 == 0, 1, -1).astype(np.int64)

print("F3 prefix q = 53 (b = (59^2 - 1)/6):")
n = np.arange(1, (59 * 59 - 1) // 6)
L, R = 6 * n - 1, 6 * n + 1
sig = lam[L] * lam[R]
print("  columns", len(n), "S1", sig.sum(), "left", lam[L].sum(), "right", lam[R].sum(),
      "indep", round(lam[L].sum() * lam[R].sum() / len(n), 2))
oL, oR = om[L], om[R]
print("  (1,1)", ((oL == 1) & (oR == 1)).sum(), " mixed", (((oL == 1) & (oR == 2)) | ((oL == 2) & (oR == 1))).sum(),
      " (2,2)", ((oL == 2) & (oR == 2)).sum())
ks = range(1, 41)
m_real = sig.mean()
m_sh, m_shc = shift_baseline(L, R, ks, lam)
print(f"  mean sign: real {m_real:+.4f}; shift {m_sh:+.4f}; shift-coprime {m_shc:+.4f}")
# visible (primes <= 53) and rough parts
def vis_sign(N, c):
    v = np.ones_like(N)
    for p in [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]:
        if p > c: break
        x = N.copy(); e = np.zeros_like(N)
        while True:
            d = x % p == 0
            if not d.any(): break
            e += d; x = np.where(d, x // p, x)
        v *= np.where(e % 2 == 0, 1, -1)
    return v
VL, VR = vis_sign(L, 53), vis_sign(R, 53)
RL, RR = lam[L] * VL, lam[R] * VR
print(f"  visible part: mean VL*VR {np.mean(VL*VR):+.4f}, product of means {VL.mean()*VR.mean():+.4f}")
print(f"  rough part:   mean RL*RR {np.mean(RL*RR):+.4f}, product of means {RL.mean()*RR.mean():+.4f}")

for q in (31, 101, 1009):
    c = q ** (2 / 3)
    n = np.arange(1, q * q // 6 + 2)
    L, R = 6 * n - 1, 6 * n + 1
    w = (L > q) & (R < q * q)
    n, L, R = n[w], L[w], R[w]
    openL, openR = lpf[L] > c, lpf[R] > c
    U = openL & openR
    oL, oR = om[L[U]], om[R[U]]
    T = ((oL == 1) & (oR == 1)).sum(); S2 = ((oL == 2) & (oR == 2)).sum(); S1 = U.sum() - T - S2
    sgU = (lam[L[U]] * lam[R[U]]).sum()
    piL, piR = (oL == 1).mean(), (oR == 1).mean()
    pooled = (2 * piL - 1) * (2 * piR - 1) * U.sum()
    # size-binned independent legs: 40 log bins of n
    nu = n[U]
    edges = np.geomspace(nu.min(), nu.max() + 1, 41)
    binned = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (nu >= lo) & (nu < hi)
        if s.sum():
            binned += (2 * (oL[s] == 1).mean() - 1) * (2 * (oR[s] == 1).mean() - 1) * s.sum()
    # shift baseline on open members: pair open left of column i with open right of column i + k (same U index)
    Lo, Ro = L[U], R[U]
    m_sh, m_shc = shift_baseline(Lo, Ro, range(1, 21), lam)
    print(f"window q={q}: |U| {U.sum()} T {T} S1 {S1} S2 {S2} sum {sgU:+d} | indep pooled {pooled:+.1f} "
          f"binned {binned:+.1f} | mean real {sgU/U.sum():+.4f} shift {m_sh:+.4f} shift-coprime {m_shc:+.4f}")
