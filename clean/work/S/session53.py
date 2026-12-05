"""Session 53, line S: the open-against-struck law OS, one tooth first.

X = the number of openings among L consecutive columns; c_k = the number of windows of the period with k
openings; A = the openings of a period; d = A / P.
  T_k P^2 = A sum_{j>=k} (L - j) c_j - (P - A) sum_{j>=k+1} j c_j
  U_k P^2 = L A sum_{j>=k} c_j - P sum_{j>=k+1} j c_j
Every comparison in integers or exact fractions.

Parts (run from work/S; <cache> = scratch directory):
  BIG  <cache> name      the large distributions: 1_23, 2_29a, 2_29b, J29
  A1   <cache>           IND with any row taken out
  A2   <cache>           the joint counts of (X, N_2): count by count, PAIR(z), E SH / E IS
  A4   <cache>           OS, SB, the convex order; whole periods of the small machines
  A5   <cache>           the identity, TS at the rows 5, 7, W d / ln P
  A6   <cache>           the recursions of T through a row
  T    <cache>           the test on B4: exhibit and parts
"""
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

import session51 as s51
import session52 as s52

T0 = time.time()
P1 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
P2 = [5, 7, 11, 13, 17, 19, 23, 29]
CH = 1 << 25


def tag(rows, teeth):
    return f"{teeth}_" + "-".join(map(str, rows))


def setup(rows, teeth, ext_len):
    P, op = s52.open_array(rows, teeth)
    ext = np.concatenate((op, op[:ext_len])) if P > ext_len else np.tile(op, ext_len // P + 2)[:P + ext_len]
    cs = np.concatenate(([0], np.cumsum(ext, dtype=np.int32)))
    return P, op, ext, cs


def dist(rows, teeth, Lmax, cache, L0=1):
    """H[L, k] = the number of windows of length L with k openings, L0 <= L <= Lmax."""
    path = os.path.join(cache, f"s53_d_{tag(rows, teeth)}_{L0}_{Lmax}.npy")
    if os.path.exists(path):
        return np.load(path)
    P, op, ext, cs = setup(rows, teeth, Lmax)
    H = np.zeros((Lmax + 1, Lmax + 2), dtype=np.int64)
    for L in range(L0, Lmax + 1):
        acc = np.zeros(L + 1, dtype=np.int64)
        for i in range(0, P, CH):
            j = min(P, i + CH)
            acc += np.bincount(cs[i + L:j + L] - cs[i:j], minlength=L + 1)
        H[L, :L + 1] = acc
    np.save(path, H)
    return H


def joint(rows, r, L0, L1, cache):
    """J[L, k, n] = windows of length L with k openings and n pairs of openings 2r apart (one tooth)."""
    path = os.path.join(cache, f"s53_j_{tag(rows, 1)}_{r}_{L0}_{L1}.npy")
    if os.path.exists(path):
        return np.load(path)
    P, op, ext, cs = setup(rows, 1, L1 + 2 * r)
    q = ext[:P + L1] & ext[2 * r:P + L1 + 2 * r]
    cq = np.concatenate(([0], np.cumsum(q, dtype=np.int32)))
    del q
    wmax = L1 - 2 * r
    J = np.zeros((L1 + 1, L1 + 2, wmax + 2), dtype=np.int64)
    for L in range(L0, L1 + 1):
        w = L - 2 * r
        Bn = w + 1
        acc = np.zeros((L + 1) * Bn, dtype=np.int64)
        for i in range(0, P, CH):
            j = min(P, i + CH)
            key = (cs[i + L:j + L] - cs[i:j]).astype(np.int64) * Bn + (cq[i + w:j + w] - cq[i:j])
            acc += np.bincount(key, minlength=(L + 1) * Bn)
        J[L, :L + 1, :Bn] = acc.reshape(L + 1, Bn)
    np.save(path, J)
    return J


def counts(H, L):
    c = [int(x) for x in H[L, :L + 1]]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def PA(rows, teeth):
    return math.prod(rows), math.prod(p - teeth for p in rows)


def TT(c, L, P, A):
    """T_k P^2 for k = 0..len(c), Python integers."""
    n = len(c)
    S1 = [0] * (n + 2)
    S2 = [0] * (n + 2)
    for j in range(n - 1, -1, -1):
        S1[j] = S1[j + 1] + (L - j) * c[j]
        S2[j] = S2[j + 1] + j * c[j]
    return [A * S1[k] - (P - A) * S2[k + 1] for k in range(n + 1)]


def UU(c, L, P, A):
    n = len(c)
    S0 = [0] * (n + 2)
    S2 = [0] * (n + 2)
    for j in range(n - 1, -1, -1):
        S0[j] = S0[j + 1] + c[j]
        S2[j] = S2[j + 1] + j * c[j]
    return [L * A * S0[k] - P * S2[k + 1] for k in range(n + 1)]


def cx_negative(c, L, P, A):
    """Indices i <= L - 2 at which the partial sum of [P(Bin <= i) - P(X <= i)] is negative (integers)."""
    cb = ca = acc = 0
    PL1 = P ** (L - 1)
    bad = []
    cc = c + [0] * (L + 1 - len(c))
    for i in range(L + 1):
        cb += math.comb(L, i) * A ** i * (P - A) ** (L - i)
        ca += cc[i] * PL1
        acc += cb - ca
        if i <= L - 2 and acc < 0:
            bad.append(i)
    assert acc == 0
    return bad


# ---------------------------------------------------------------- the large distributions
def part_big(cache, name):
    if name == "1_23":
        dist(P1[:9], 1, 180, cache)
    elif name == "2_29a":
        dist(P2, 2, 40, cache)
    elif name == "2_29b":
        dist(P2, 2, 80, cache, L0=41)
    elif name == "J29":
        joint(P1[:9], 29, 59, 116, cache)
    print(f"{name} done [{time.time() - T0:.0f}s]")


def dist_529(cache):
    Ha = dist(P2, 2, 40, cache)
    Hb = dist(P2, 2, 80, cache, L0=41)
    Hb[:41, :42] = Ha[:41, :42]
    return Hb


# ---------------------------------------------------------------- A1
def d3_cells(cR, cM, r, t, L, zden=20):
    """The j in 0..zden-1 with D3 > 0 at z = j / zden."""
    out = []
    for j in range(zden):
        lhs = 0
        for k in range(len(cR) - 1, -1, -1):          # sum cR_k j^k zden^(L-k)
            lhs += cR[k] * j ** k * zden ** (L - k)
        nw = j * r + t * (zden - j)
        rhs = 0
        for k in range(len(cM) - 1, -1, -1):
            rhs += cM[k] * nw ** k * (zden * r) ** (L - k)
        if lhs * r ** (L - 1) > rhs:
            out.append(j)
    return out


def d3_value(cR, PR, cM, PM, AR, r, t, L, z):
    w = z + t * (1 - z) / r
    eR = sum(Fraction(cR[k], PR) * z ** k for k in range(len(cR)))
    eM = sum(Fraction(cM[k], PM) * w ** k for k in range(len(cM)))
    d = Fraction(AR, PR)
    return eR - eM, (1 - d * (1 - z)) ** L - eM


def part_a1(cache):
    print("== A1: IND with any row taken out ==")
    for teeth, tops in ((1, (7, 11, 13)), (2, (11, 13, 17))):
        plist = P1 if teeth == 1 else P2
        for q in tops:
            R = [p for p in plist if p <= q]
            Lmax = 6 * q + 40
            HR = dist(R, teeth, Lmax, cache)
            PR, AR = PA(R, teeth)
            line = []
            for r in R:
                M = [p for p in R if p != r]
                HM = dist(M, teeth, Lmax, cache)
                PM, AM = PA(M, teeth)
                pos, best, bestr = [], None, None
                for L in range(1, Lmax + 1):
                    cR, cM = counts(HR, L), counts(HM, L)
                    for j in d3_cells(cR, cM, r, teeth, L):
                        v, room = d3_value(cR, PR, cM, PM, AR, r, teeth, L, Fraction(j, 20))
                        pos.append((L, j))
                        if best is None or v > best[0]:
                            best = (v, L, j)
                        if bestr is None or v / room > bestr[0]:
                            bestr = (v / room, L, j)
                s = f"row {r}: {len(pos)} of {20 * Lmax}"
                if pos:
                    s += (f" (largest D3 {float(best[0]):.3e} at (L, z) = ({best[1]}, {best[2]}/20); largest D3/Room"
                          f" {float(bestr[0]):.4f} at ({bestr[1]}, {bestr[2]}/20); lengths {sorted({p[0] for p in pos})})")
                line.append(s)
            print(f"teeth {teeth}, R = rows to {q}, L <= {Lmax}: " + "; ".join(line) + f" [{time.time() - T0:.0f}s]")
    # the two large top rows
    R, M = P1[:9], P1[:8]
    HR, HM = dist(R, 1, 180, cache), dist(M, 1, 180, cache)
    pos = sum(len(d3_cells(counts(HR, L), counts(HM, L), 23, 1, L)) for L in range(1, 181))
    print(f"one tooth, R = 2..23, top row 23, L <= 180: {pos} of 3600 [{time.time() - T0:.0f}s]")
    HR, HM = dist_529(cache), dist(P2[:7], 2, 80, cache)
    pos = sum(len(d3_cells(counts(HR, L), counts(HM, L), 29, 2, L)) for L in range(1, 81))
    print(f"two teeth, R = 5..29, top row 29, L <= 80: {pos} of 1600 [{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- A2
def pair_tables(J, L, r):
    """c_k and n_k = sum of N_2 over the windows with k openings."""
    w = L - 2 * r
    blk = J[L, :L + 1, :w + 1]
    c = [int(x) for x in blk.sum(axis=1)]
    n = [int(x) for x in (blk * np.arange(w + 1)[None, :]).sum(axis=1)]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
        n.pop()
    return c, n


def part_a2(cache):
    print("== A2: count by count, PAIR(z) at small z ==")
    for M, r in ((P1[:3], 7), (P1[:8], 23), (P1[:9], 29)):
        J = joint(M, r, 2 * r + 1, 4 * r, cache)
        P, A = PA(M, 1)
        cells = over = big = 0
        top_big = Fraction(0)
        exc = []
        for L in range(2 * r + 1, 4 * r + 1):
            c, n = pair_tables(J, L, r)
            for k in range(2, len(c)):
                if c[k] == 0:
                    continue
                cells += 1
                ratio = Fraction(r * n[k], math.comb(k, 2) * c[k])
                kmin = min(i for i in range(len(c)) if c[i])
                if ratio > 1:
                    over += 1
                    exc.append((L, k, c[k], n[k], round(float(ratio), 4), "least count" if k == kmin else f"least count {kmin}"))
                if c[k] >= 1000:
                    big += 1
                    top_big = max(top_big, ratio)
        print(f"M = 2..{M[-1]}, r = {r}: cells {cells}; ratio above 1 at {over}: (L, k, windows, pairs, ratio) {exc};"
              f" cells with 1,000 windows or more: {big}, largest ratio {float(top_big):.4f} [{time.time() - T0:.0f}s]")
    for M, r, L, zs in ((P1[:3], 7, 20, (Fraction(1, 1000), Fraction(1, 100), Fraction(1, 20), Fraction(1, 4))),
                        (P1[:8], 23, 70, (Fraction(1, 1000),))):
        J = joint(M, r, 2 * r + 1, 4 * r, cache)
        P, A = PA(M, 1)
        c, n = pair_tables(J, L, r)
        vals = []
        for z in zs:
            num = sum(Fraction(n[k]) * z ** (k - 2) for k in range(2, len(c)))
            den = sum(Fraction(math.comb(k, 2) * c[k]) * z ** (k - 2) for k in range(2, len(c)))
            vals.append(f"z={z}: {float(r * num / den):.4f}")
        top = Fraction(0)
        for i in range(1, 751):
            z = Fraction(i, 1000)
            eps = (1 - z) / r
            sh = sum(Fraction(n[k]) * z ** (k - 2) for k in range(2, len(c))) * (1 - z) ** 2 / r
            IS = sum(Fraction(c[k]) * ((z + eps) ** k - z ** k - k * eps * z ** (k - 1)) for k in range(1, len(c)))
            top = max(top, sh / IS)
        print(f"PAIR(z), M = 2..{M[-1]}, r = {r}, L = {L}: " + ", ".join(vals) + f"; E SH / E IS on z = 1/1000..3/4: largest {float(top):.4f}")


# ---------------------------------------------------------------- A4
def os_np(c, L, P, A):
    j = np.arange(len(c), dtype=np.int64)
    S1 = np.cumsum(((L - j) * c)[::-1])[::-1]
    S2 = np.concatenate((np.cumsum((j * c)[::-1])[::-1][1:], [0]))
    S0 = np.cumsum(c[::-1])[::-1]
    return A * S1 - (P - A) * S2, L * A * S0 - P * S2


def whole_period(rows, teeth):
    P, A = PA(rows, teeth)
    assert P * P * A < 2 ** 62
    _, op, ext, cs = setup(rows, teeth, P)
    badT, badU = [], []
    for L in range(1, P + 1):
        c = np.bincount(cs[L:L + P] - cs[:P])
        T, U = os_np(c.astype(np.int64), L, P, A)
        if (T < 0).any():
            badT += [(L, int(k)) for k in np.flatnonzero(T < 0)]
        if (U < 0).any():
            badU += [(L, int(k)) for k in np.flatnonzero(U < 0)]
    return P, badT, badU


def part_a4(cache):
    print("== A4: OS, SB, the convex order ==")
    for teeth, sets in ((1, (P1[:1], P1[:2], P1[:3], P1[:4], P1[:5], P1[:6])), (2, (P2[:1], P2[:2], P2[:3], P2[:4], P2[:5]))):
        for rows in sets:
            P, badT, badU = whole_period(rows, teeth)
            print(f"teeth {teeth}, rows to {rows[-1]}, every L of the period {P}: T_k < 0 at {len(badT)} {badT[:8]}; U_k < 0 at {len(badU)}"
                  f" [{time.time() - T0:.0f}s]")
    jobs = [(1, P1[:5], 300), (1, P1[:6], 200), (1, P1[:7], 200), (1, P1[:8], 178), (1, P1[:9], 180),
            (2, P2[:1], 60), (2, P2[:2], 60), (2, P2[:3], 300), (2, P2[:4], 300), (2, P2[:5], 200), (2, P2[:6], 200), (2, P2[:7], 178), (2, P2, 80)]
    for teeth, rows, Lmax in jobs:
        if teeth == 2 and rows == P2:
            H = dist_529(cache)
        elif Lmax == 178:
            H = np.load(os.path.join(cache, f"s52_dist_{teeth}_{rows[-1]}.npy"))
        else:
            H = dist(rows, teeth, Lmax, cache)
        P, A = PA(rows, teeth)
        nT = nU = nC = 0
        firstT = []
        for L in range(1, Lmax + 1):
            c = counts(H, L)
            t = TT(c, L, P, A)
            u = UU(c, L, P, A)
            assert t[0] == 0 and u[0] == 0
            bt = [k for k in range(len(t)) if t[k] < 0]
            nT += len(bt)
            firstT += [(L, k) for k in bt]
            nU += sum(1 for x in u if x < 0)
            nC += len(cx_negative(c, L, P, A))
        print(f"teeth {teeth}, rows to {rows[-1]}, L <= {Lmax}: OS exceptions {nT} {firstT[:6]}; SB exceptions {nU}; convex order exceptions {nC}"
              f" [{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- A5
def sturm_positive_roots(co):
    """Number of distinct real roots in (0, inf) of the polynomial with coefficients co (low to high)."""
    p = [Fraction(x) for x in co]
    while p and p[-1] == 0:
        p.pop()
    while p and p[0] == 0:
        p.pop(0)
    if len(p) <= 1:
        return 0

    def deriv(a):
        return [a[i] * i for i in range(1, len(a))]

    def rem(a, b):
        a = a[:]
        while len(a) >= len(b) and any(a):
            f = a[-1] / b[-1]
            s = len(a) - len(b)
            for i in range(len(b)):
                a[i + s] -= f * b[i]
            a.pop()
        while a and a[-1] == 0:
            a.pop()
        return a

    seq = [p, deriv(p)]
    while len(seq[-1]) > 1:
        rr = rem(seq[-2], seq[-1])
        if not rr:
            break
        seq.append([-x for x in rr])

    def changes(vals):
        vals = [v for v in vals if v != 0]
        return sum(1 for i in range(len(vals) - 1) if (vals[i] > 0) != (vals[i + 1] > 0))

    at0 = [next(x for x in s if x != 0) if s[0] == 0 else s[0] for s in seq]
    atinf = [s[-1] for s in seq]
    return changes(at0) - changes(atinf)


def part_a5(cache):
    print("== A5: the identity, TS at the rows 5, 7, W d / ln P ==")
    nchk = 0
    for teeth, rows in ((2, P2[:1]), (2, P2[:2]), (2, P2[:3]), (1, P1[:4]), (1, P1[:5])):
        H = dist(rows, teeth, 60, cache)
        P, A = PA(rows, teeth)
        d = Fraction(A, P)
        for L in range(1, 41):
            c = counts(H, L)
            t = TT(c, L, P, A)
            u = UU(c, L, P, A)
            for z in (Fraction(1, 4), Fraction(3, 2)):
                G = sum(Fraction(c[k], P) * z ** k for k in range(len(c)))
                G1 = sum(Fraction(c[k], P) * k * z ** (k - 1) for k in range(1, len(c)))
                assert (1 - d + d * z) * G1 - L * d * G == (1 - z) * sum(Fraction(t[k], P * P) * z ** (k - 1) for k in range(1, len(t)))
                assert G1 - L * d * G == (1 - z) * sum(Fraction(u[k], P * P) * z ** (k - 1) for k in range(1, len(u)))
                nchk += 2
    print(f"both identities, exact fractions, five machines, L <= 40, z = 1/4 and 3/2: {nchk} checks, 0 differences")
    rows = P2[:2]
    H = dist(rows, 2, 60, cache)
    P, A = PA(rows, 2)
    out = []
    for L in range(1, 36):
        c = counts(H, L)
        t = TT(c, L, P, A)
        if any(x < 0 for x in t):
            out.append((L, [k for k in range(len(t)) if t[k] < 0], sturm_positive_roots(t[1:])))
    print(f"rows 5, 7: lengths <= 35 with a negative T_k: (L, k, real roots of sum T_k z^(k-1) in z > 0): {out}")
    pr = s52.primes_to(1_000_000)
    d, th = 1.0, 0.0
    low, least_other = [], (9.0, None)
    for p in pr:
        p = int(p)
        if p < 5:
            continue
        d *= 1 - 2 / p
        th += math.log(p)
        v = s51.window(p) * d / th
        if v <= 1:
            low.append((p, round(v, 4)))
        else:
            least_other = min(least_other, (v, p))
    print(f"W d / ln P at most 1 at {low}; least elsewhere {least_other[0]:.4f} at q = {least_other[1]} (primes 5..{int(pr[-1])})")


# ---------------------------------------------------------------- A6
def easy_formula(c, L, P, A, r, t):
    """T'_k P^2 r^2 by the easy-row recursion from the counts of M."""
    tt = TT(c, L, P, A) + [0, 0]
    cc = c + [0, 0, 0]
    return [r * (r - t * (k + 1)) * tt[k] + k * t * r * tt[k + 1] + t * t * A * k * ((k + 1) * cc[k + 1] + (L - k) * cc[k])
            for k in range(len(c) + 1)]


def shared_term(n, L, P, A, r, k):
    nn = n + [0, 0, 0, 0]
    return A * (r - 1) * (L - k) * nn[k] - (A * (r - 1) * (L - 2 * k) + (k + 1) * P * r) * nn[k + 1] + k * (P * r - A * (r - 1)) * nn[k + 2]


def part_a6(cache):
    print("== A6: the recursions of T through a row ==")
    cells = diff = 0
    past = []
    for teeth, M, r in ((1, [2, 3, 5], 7), (1, [2, 3, 5], 11), (1, [2, 3, 5, 7], 11), (1, [2, 3, 5, 7], 13),
                        (2, [5, 7], 31), (2, [5, 7, 11], 37), (2, [5], 23)):
        a = s51.a_of(r)
        rng = 2 * r if teeth == 1 else min(a, r - a)
        R = sorted(M + [r])
        HM, HR = dist(M, teeth, rng + 1, cache), dist(R, teeth, rng + 1, cache)
        P, A = PA(M, teeth)
        PR, AR = PA(R, teeth)
        neg = 0
        for L in range(1, rng + 2):
            cM, cR = counts(HM, L), counts(HR, L)
            f = easy_formula(cM, L, P, A, r, teeth)
            tr = TT(cR, L, PR, AR) + [0] * len(f)
            bad = sum(1 for k in range(1, len(cM)) if f[k] != tr[k])
            if L <= rng:
                cells += len(cM) - 1
                diff += bad
                neg += sum(1 for k in range(len(cM)) if tr[k] < 0)
            elif bad:
                past.append((M, r, L, bad))
        print(f"teeth {teeth}, M = {M}, r = {r}: range L <= {rng}; OS exceptions on M + r in the range {neg}")
    print(f"easy row: {cells} cells, {diff} differences; one length past the range, cells that differ: {past}")
    cells = diff = neg = 0
    for q, r in ((5, 7), (7, 11), (11, 13), (13, 17)):
        M = [p for p in P1 if p <= q]
        J = joint(M, r, 2 * r + 1, 4 * r, cache)
        HR = dist(M + [r], 1, 4 * r, cache)
        P, A = PA(M, 1)
        for L in range(2 * r + 1, 4 * r + 1):
            c, n = pair_tables(J, L, r)
            f = easy_formula(c, L, P, A, r, 1)
            tr = TT(counts(HR, L), L, P * r, A * (r - 1)) + [0] * (len(f) + 2)
            for k in range(1, len(c)):
                cells += 1
                diff += f[k] + shared_term(n, L, P, A, r, k) != tr[k]
                neg += tr[k] < 0
    print(f"first shared range, four pairs: {cells} cells, {diff} differences, T'_k < 0 at {neg} [{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- the test on B4
def exhibit(M, r, L, k):
    P, op, ext, cs = setup(M, 1, L + 2 * r)
    q = ext[:P + L] & ext[2 * r:P + L + 2 * r]
    cq = np.concatenate(([0], np.cumsum(q, dtype=np.int32)))
    X = cs[L:L + P] - cs[:P]
    N = cq[L - 2 * r:L - 2 * r + P] - cq[:P]
    kmin = int(X.min())
    idx = np.flatnonzero((X == k) & (N >= 1))
    print(f"M = 2..{M[-1]}, r = {r}, L = {L}, k = {k}: least count of the length {kmin}; windows with {k} openings {int((X == k).sum())};"
          f" of them with a pair {2 * r} apart: {len(idx)}")
    for x in idx:
        x = int(x)
        cols = [x + i for i in range(L)]
        ops = [c for c in cols if ext[c]]
        sgn = lambda v: v - P if v > P // 2 else v
        pairs = [(sgn(s), sgn(s + 2 * r)) for s in ops if s + 2 * r in ops]
        between = range(ops[0] + 1, ops[-1])
        strikers = {}
        for c in between:
            if not ext[c]:
                fs = tuple(p for p in M if c % p == 0)
                strikers[c] = fs
        used = sorted({p for fs in strikers.values() for p in fs})
        alone = sorted({fs[0] for fs in strikers.values() if len(fs) == 1})
        gaps = [ops[i + 1] - ops[i] for i in range(len(ops) - 1)]
        print(f"   start {sgn(x)} (to {sgn(x) + L - 1}): openings {[sgn(o) for o in ops]}; gaps {gaps}; flanks {ops[0] - x}, {x + L - 1 - ops[-1]};"
              f" pair {pairs}; rows striking between the openings {used}; rows that are the only striker of a column there {alone}")


def part_t(cache):
    print("== the test on B4: the first shared range, one tooth ==")
    exhibit(P1[:3], 7, 20, 4)
    exhibit(P1[:8], 23, 70, 6)
    exhibit(P1[:8], 23, 71, 6)
    for q, r in ((5, 7), (7, 11), (11, 13), (13, 17), (17, 19), (19, 23)):
        M = [p for p in P1 if p <= q]
        J = joint(M, r, 2 * r + 1, 4 * r, cache)
        HR = dist(M + [r], 1, 180 if r == 23 else 4 * r, cache)
        P, A = PA(M, 1)
        cells = gate = negT = 0
        tail_top, tail_exc = (Fraction(0), None), 0
        p3neg = p3cells = 0
        least = (Fraction(10 ** 6), None)
        ub_top, ub_exc = (Fraction(0), None), 0
        low_exc = 0
        zero12 = neg12 = kover = 0
        for L in range(2 * r + 1, 4 * r + 1):
            c, n = pair_tables(J, L, r)
            kmin = min(i for i in range(len(c)) if c[i])
            f = easy_formula(c, L, P, A, r, 1)
            tt = TT(c, L, P, A) + [0, 0]
            cc = c + [0, 0, 0]
            nn = n + [0, 0, 0, 0]
            tr = TT(counts(HR, L), L, P * r, A * (r - 1)) + [0] * (len(f) + 2)
            # tails
            sn = sc = 0
            tails = {}
            for k in range(len(c) - 1, 1, -1):
                sn += n[k]
                sc += math.comb(k, 2) * c[k]
                tails[k] = (sn, sc)
            for k, (sn, sc) in tails.items():
                if sc:
                    ratio = Fraction(r * sn, sc)
                    tail_exc += ratio > 1
                    if ratio > tail_top[0]:
                        tail_top = (ratio, (L, k))
            ln = lc = 0
            for k in range(2, len(c)):
                ln += n[k]
                lc += math.comb(k, 2) * c[k]
                low_exc += r * ln > lc
            for k in range(1, len(c)):
                cells += 1
                part1 = r * (r - (k + 1)) * tt[k] + k * r * tt[k + 1]
                part2 = A * k * ((k + 1) * cc[k + 1] + (L - k) * cc[k])
                part3 = shared_term(n, L, P, A, r, k)
                assert part1 + part2 == f[k]
                gate += part1 + part2 + part3 != tr[k]
                negT += tr[k] < 0
                if nn[k] or nn[k + 1] or nn[k + 2]:
                    p3cells += 1
                    p3neg += part3 < 0
                if part1 + part2 > 0:
                    ratio = Fraction(tr[k], part1 + part2)
                    if ratio < least[0]:
                        least = (ratio, (L, k, kmin))
                    ub = Fraction((A * (r - 1) * (L - 2 * k) + (k + 1) * P * r) * nn[k + 1], part1 + part2)
                    ub_exc += ub > 1
                    if ub > ub_top[0]:
                        ub_top = (ub, (L, k, kmin))
                else:
                    zero12 += 1
                    neg12 += part1 + part2 < 0
                    kover += k >= r - 1 and part1 + part2 < 0
                    assert part3 >= 0
        print(f"top row {r} on 2..{q}: cells {cells}; gate differences {gate}; T'_k < 0 at {negT};"
              f" upper tails above 1: {tail_exc}, largest {float(tail_top[0]):.4f} at (L, k) = {tail_top[1]}; lower tails above 1 at {low_exc};"
              f" shared term negative at {p3neg} of {p3cells}; least T'/(part 1 + part 2) {float(least[0]):.4f} at (L, k, least count) = {least[1]};"
              f" UB above 1 at {ub_exc}, largest {float(ub_top[0]):.4f} at {ub_top[1]}; cells with part 1 + part 2 <= 0: {zero12}, below zero {neg12} (all at k >= r - 1: {kover == neg12})"
              f" [{time.time() - T0:.0f}s]")
        if r in (7, 23):
            L = 20 if r == 7 else 70
            c, n = pair_tables(J, L, r)
            tt = TT(c, L, P, A) + [0, 0]
            cc = c + [0, 0, 0]
            tr = TT(counts(HR, L), L, P * r, A * (r - 1)) + [0] * (len(c) + 3)
            sc = Fraction(1, (P * r) ** 2)
            print(f"   the cell L = {L}: k, c_k, P nu_k, part 1, part 2, part 3, T'_k:")
            for k in range(1, len(c)):
                if c[k] == 0 and cc[k + 1] == 0 and tr[k] == 0:
                    continue
                part1 = r * (r - (k + 1)) * tt[k] + k * r * tt[k + 1]
                part2 = A * k * ((k + 1) * cc[k + 1] + (L - k) * cc[k])
                part3 = shared_term(n, L, P, A, r, k)
                print(f"      {k:3d} {c[k]:9d} {n[k]:8d} {float(part1 * sc):.4e} {float(part2 * sc):.4e} {float(part3 * sc):+.4e} {float(tr[k] * sc):.4e}")


if __name__ == "__main__":
    part, cache = sys.argv[1], sys.argv[2]
    if part == "BIG":
        part_big(cache, sys.argv[3])
    elif part == "A1":
        part_a1(cache)
    elif part == "A2":
        part_a2(cache)
    elif part == "A4":
        part_a4(cache)
    elif part == "A5":
        part_a5(cache)
    elif part == "A6":
        part_a6(cache)
    elif part == "T":
        part_t(cache)
