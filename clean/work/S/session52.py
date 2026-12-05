"""Session 52, line S: one prime first, then the pair.

One tooth: rows 2, 3, 5..q; row p strikes column n iff p | n.  Two teeth: rows 5..q; row p strikes the
columns c = +-u_p (mod p).  X_L = the number of openings among L consecutive columns.

Parts (run from work/S):
  C0             the rate W (-ln(1 - d)) / ln P, every prime
  B1  [Q]        the free lap: exact variance, proved bound, exact n(l) for l <= 20
  B2             one tooth: gap histograms to 29, hazard, B, lap share; the row tests to 2..19
  B3             the candidates SD and H at the owner's instances
  B4             the mean law M1
  D   <cache>    the distributions of X_L (one tooth 2..2 to 2..19, two teeth 5..5 to 5..23), saved
  B5  <cache>    GF on the grids and the integer certificate
  C3  <cache>    the test: the row with a shared phase
"""
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

import session51 as s51

T0 = time.time()
P1 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
P2 = [5, 7, 11, 13, 17, 19, 23, 29]
LMAX = 178


def primes_to(n):
    sv = np.ones(n + 1, dtype=bool)
    sv[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sv[i]:
            sv[i * i::i] = False
    return np.flatnonzero(sv)


def open_array(rows, teeth):
    P = math.prod(rows)
    struck = np.zeros(P, dtype=bool)
    for p in rows:
        if teeth == 1:
            struck[0::p] = True
        else:
            struck[s51.u(p)::p] = True
            struck[(-s51.u(p)) % p::p] = True
    return P, ~struck


# ---------------------------------------------------------------- C0
def part_c0(Q=1_000_000):
    print("== C0: the rate W (-ln(1 - d)) / ln P ==")
    pr = primes_to(Q)
    d2, th2 = 1.0, 0.0
    d1, th1 = 0.5 * (2 / 3), math.log(6)
    low2 = (9.0, None)
    low2b = (9.0, None)
    low1 = (9.0, None)
    worst_proved = (9.0, None)
    for p in pr:
        p = int(p)
        if p < 5:
            continue
        d2 *= 1 - 2 / p
        th2 += math.log(p)
        d1 *= 1 - 1 / p
        th1 += math.log(p)
        W = s51.window(p)
        r2 = W * (-math.log1p(-d2)) / th2
        r1 = (p * p - p) * (-math.log1p(-d1)) / th1
        if p <= 31 or p in (97, 101, 997, 9973, 99991, 999983):
            print(f"q={p}: two teeth W={W} d={d2:.6f} rate={r2:.3f}; one tooth d={d1:.6f} rate={r1:.3f}")
        low2 = min(low2, (r2, p))
        low1 = min(low1, (r1, p))
        if p >= 100:
            low2b = min(low2b, (r2, p))
            lq = math.log(p)
            dlow = 2.4972 * (1 - 1 / lq ** 2) ** 2 / lq ** 2
            proved = ((p * p - p - 2) / 6) * dlow / (1.01624 * p)
            worst_proved = min(worst_proved, (proved, p))
            assert dlow < d2
    print(f"least rate, two teeth, primes 5..{Q}: {low2[0]:.4f} at q={low2[1]}; from 100 on: {low2b[0]:.3f} at"
          f" q={low2b[1]}; one tooth least {low1[0]:.3f} at q={low1[1]}")
    print(f"proved lower bound of the rate, primes 100..{Q}: least {worst_proved[0]:.3f} at q={worst_proved[1]}")


# ---------------------------------------------------------------- B1
def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    tbl = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)
    v = x.view(np.uint16).reshape(-1, 4)
    return tbl[v[:, 0]] + tbl[v[:, 1]] + tbl[v[:, 2]] + tbl[v[:, 3]]


def n_exact(rows, lmax=20):
    """n(l) = N(l)/P for l = 0..lmax by inclusion and exclusion over the subsets of [0, lmax)."""
    M = 1 << lmax
    pc = np.zeros(M, dtype=np.int64)
    for j in range(lmax):
        pc[1 << j:1 << (j + 1)] = pc[0:1 << j] + 1
    term = np.ones(M)
    for p in rows:
        a = s51.a_of(p)
        if p > 3 * lmax + 1:
            term *= 1 - 2 * pc / p
        else:
            pm = np.zeros(M, dtype=np.uint64)
            for j in range(lmax):
                bits = np.uint64((1 << (j % p)) | (1 << ((j - a) % p)))
                pm[1 << j:1 << (j + 1)] = pm[0:1 << j] | bits
            term *= 1 - popcount64(pm) / p
    term *= 1 - 2 * (pc & 1)
    c = np.cumsum(term)
    return [1.0] + [float(c[(1 << l) - 1]) for l in range(1, lmax + 1)]


def part_b1(Q=60000, Lmax=1500):
    print("== B1: the lap length is free ==")
    pr = [int(p) for p in primes_to(Q) if p >= 5]
    A = np.ones(Lmax + 1)
    beta, d, theta, Cq = 1.0, 1.0, 0.0, 1.0
    fails, marks = [], {}
    l = np.arange(1, Lmax + 1)
    for p in pr:
        a = s51.a_of(p)
        A[p::p] *= (p - 2) / (p - 4)
        A[a::p] *= (p - 3) / (p - 4)
        A[p - a::p] *= (p - 3) / (p - 4)
        beta *= p * (p - 4) / ((p - 2) * (p - 2))
        d *= 1 - 2 / p
        theta += math.log(p)
        Cq *= 1 + 4 / (p * p)
        W = s51.window(p)
        S = np.concatenate(([0.0], np.cumsum(beta * A[1:Lmax + 1] - 1)))      # S[m], m = 0..Lmax
        T = np.concatenate(([0.0], np.cumsum(S[:Lmax])))[1:]                  # T(l) = S(1) + .. + S(l-1), l = 1..Lmax
        var = l * d * (1 - d) + 2 * d * d * T
        bl = var / (l * d) ** 2
        k = W // l
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(k >= 1, np.where(bl > 1e-14, k * np.log(1 / np.maximum(bl, 1e-300)), np.inf), -np.inf) / theta
        j = int(np.argmax(score))
        if score[j] < 1:
            fails.append(p)
        if p in (97, 997, 4999, 9973, 59999):
            marks[p] = (int(l[j]), l[j] * d, bl[j], score[j])
    print(f"exact variance, primes 5..{pr[-1]}, every l <= {Lmax}: no l reaches the need at {len(fails)} primes: {fails}")
    for p, v in marks.items():
        print(f"   q={p}: best l={v[0]}, l d={v[1]:.2f}, beta={v[2]:.3f}, {v[3]:.1f} times the need")
    # the proved bound, every l
    prA = [int(p) for p in primes_to(10_000_000) if p >= 5]
    d, theta, Cq = 1.0, 0.0, 1.0
    last_fail, nfail_after = None, 0
    for p in prA:
        d *= 1 - 2 / p
        theta += math.log(p)
        Cq *= 1 + 4 / (p * p)
        W = s51.window(p)
        if W < 1:
            continue
        c = (Cq - d * d) / (d * d)
        if p <= 200_000:
            lo, hi = max(1, int(c)), min(W, int(12 * c) + 2)
            ll = np.arange(lo, hi + 1)
            sc = (W // ll) * np.log(ll / c) / theta
            best = float(sc.max()) if len(ll) else -1.0
        else:
            best = -1.0
            for ll in (int(2.0 * c), int(math.e * c), int(3.5 * c)):
                if 1 <= ll <= W:
                    best = max(best, (W // ll) * math.log(ll / c) / theta)
        if best < 1:
            last_fail = p
    nxt = prA[prA.index(last_fail) + 1]
    print(f"proved bound Var X_l <= l (C_q - d^2), every prime to {prA[-1]}: last failing prime {last_fail}; next prime {nxt}"
          f" [{time.time() - T0:.0f}s]")
    # exact n(l)
    P23 = 37182145
    rows = [5, 7, 11, 13, 17, 19, 23]
    n23 = n_exact(rows)
    P, cnt = s51.hist_of(23, None)
    N = s51.N_of(cnt)
    worst = max(abs(n23[i] - N[i] / P) for i in range(21))
    print(f"gate, q=23: n(2)={n23[2]:.6f} n(7)={n23[7]:.6f}; against the period, l = 0..20: largest difference {worst:.2e}")
    out = []
    for q in (23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79):
        rows = [int(p) for p in primes_to(q) if p >= 5]
        nn = n_exact(rows)
        lnP = sum(math.log(p) for p in rows)
        W = s51.window(q)
        best = max(((W // i) * math.log(1 / nn[i]) / lnP, i) for i in range(1, 21) if nn[i] > 1e-12)
        out.append((q, round(best[0], 2), best[1]))
    print("exact n(l), l <= 20: floor(W/l) ln(1/n(l)) / ln P, best l:", out, f"[{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- B2
def hist_one_tooth(rows, chunk=1 << 27):
    P = math.prod(rows)
    cnt = np.zeros(64, dtype=np.int64)
    first = last = None
    for c0 in range(0, P, chunk):
        ln = min(chunk, P - c0)
        struck = np.zeros(ln, dtype=bool)
        for p in rows:
            struck[(-c0) % p::p] = True
        o = np.flatnonzero(~struck)
        if len(o) == 0:
            continue
        if first is None:
            first = c0 + int(o[0])
        else:
            cnt[c0 + int(o[0]) - last] += 1
        cnt += np.bincount(np.diff(o), minlength=64)[:64]
        last = c0 + int(o[-1])
    cnt[first + P - last] += 1
    return P, [int(v) for v in np.trim_zeros(cnt, "b")]


def row_tests(rows, teeth, verbose=False):
    """Session 51's test of the next column, for either machine. Returns the exceptions with their counts."""
    n = len(rows)
    P = math.prod(rows)
    m = np.zeros(P, dtype=np.uint16)
    for i, p in enumerate(rows):
        if teeth == 1:
            m[0::p] |= np.uint16(1 << i)
        else:
            m[s51.u(p)::p] |= np.uint16(1 << i)
            m[(-s51.u(p)) % p::p] |= np.uint16(1 << i)
    op = np.flatnonzero(m == 0)
    idx = np.arange(P, dtype=np.int64)
    nxt = np.full(P, -1, dtype=np.int64)
    nxt[op] = op
    # next opening at or after x (cyclic): fill backwards
    nx = np.where(m == 0, idx, 2 * P)
    nx = np.minimum.accumulate(nx[::-1])[::-1]
    nx = np.where(nx >= 2 * P, int(op[0]) + P, nx) - idx
    F = int(nx.max()) + 1
    sel = np.flatnonzero(nx >= 1)
    pat = np.arange(1 << n)
    rs, chu, chd = [], [], []
    cells = 0
    for L in range(1, F):
        sel = sel[nx[sel] >= L]
        NL = len(sel)
        hst = np.bincount(m[(sel + L) % P], minlength=1 << n).astype(np.int64)
        for i, p in enumerate(rows):
            cells += 1
            s = int(hst[(pat >> i) & 1 == 1].sum())
            if s * p > teeth * NL:
                rs.append((L, p, s, NL, round(s * p / (teeth * NL), 3)))
        for order, store in ((list(range(n)), chu), (list(range(n))[::-1], chd)):
            mask = 0
            for i in order:
                base = int(hst[(pat & mask) == 0].sum())
                mask |= 1 << i
                keep = int(hst[(pat & mask) == 0].sum())
                if base == 0:
                    break
                p = rows[i]
                if keep * p < base * (p - teeth):
                    shared = (p <= L) if teeth == 1 else (p <= 3 * L + 1)
                    store.append((L, p, base - keep, base, round(keep / base / (1 - teeth / p), 3), "low" if shared else "HIGH"))
    return F, cells, rs, chu, chd


def part_b2():
    print("== B2: one tooth ==")
    for q in (5, 7, 11, 13, 17, 19, 23, 29):
        rows = [p for p in P1 if p <= q]
        P, cnt = hist_one_tooth(rows)
        F = len(cnt) - 1
        A = sum(cnt)
        N = s51.N_of(cnt)
        assert N[0] == P and A == math.prod(p - 1 for p in rows)
        d = Fraction(A, P)
        h = [Fraction(N[L] - N[L + 1], N[L]) for L in range(F)]
        exc = [L for L in range(F) if h[L] < d]
        best = min(range(1, F), key=lambda L: h[L])
        pairs = [(Fraction(N[a] * N[b], N[a + b] * P), a, b) for a in range(1, F) for b in range(a, F) if a + b < F]
        bad = [v for v in pairs if v[0] < 1]
        mn = min(pairs)
        W = q * q - q
        rho = math.exp(-math.log(P) / (W // q))
        lap = max((Fraction(N[a + q], N[a]) if a + q <= F else Fraction(0), -a) for a in range(F))
        print(f"q={q}: P={P} F={F} d={float(d):.5f} hazard exceptions {len(exc)}; least h/d (L>=1) {float(h[best] / d):.3f} at L={best};"
              f" B pairs {len(pairs)}, exceptions {len(bad)}, closest {float(mn[0]):.3f} at ({mn[1]},{mn[2]});"
              f" lap share largest {float(lap[0]):.5f} at a={-lap[1]} against {rho:.3f} [{time.time() - T0:.0f}s]")
    for q in (5, 7, 11, 13, 17, 19):
        rows = [p for p in P1 if p <= q]
        F, cells, rs, chu, chd = row_tests(rows, 1)
        print(f"rows 2..{q}: F={F} cells {cells}; RS exceptions {len(rs)} (L, row, strikes, runs, ratio), rows above L among"
              f" them {sum(1 for e in rs if e[1] > e[0])}: {rs[:12]}")
        print(f"   CH increasing {len(chu)}: {chu[:10]}")
        print(f"   CH decreasing {len(chd)}: {chd[:10]}")
        if q in (7, 13, 19):
            want = {7: [(8, 5)], 13: [(16, 7)], 19: [(20, 5), (18, 3)]}[q]
            for L, p in want:
                print(f"   cells (L={L}, row {p}): RS {[e for e in rs if e[0] == L and e[1] == p]} inc {[e for e in chu if e[0] == L and e[1] == p]}"
                      f" dec {[e for e in chd if e[0] == L and e[1] == p]}")
    print(f"[{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- B3
def sd_table(rows, teeth, L):
    P, op = open_array(rows, teeth)
    o2 = np.concatenate((op, op[:L + 1])).astype(np.int64)
    cs = np.concatenate(([0], np.cumsum(o2)))
    X = cs[L:L + P] - cs[:P]                    # columns x .. x+L-1
    Y = (cs[1 + L:1 + L + P] - cs[1:1 + P])[op]  # (o, o+L]
    hx = np.bincount(X, minlength=L + 1)
    hy = np.bincount(Y, minlength=L + 1)
    cx = np.cumsum(hx) / P
    cy = np.cumsum(hy) / len(Y)
    return cx, cy


def part_b3():
    print("== B3: SD and H at the owner's instances ==")
    for rows, teeth, L, k in (([5, 7], 2, 5, 2), ([5, 7], 2, 7, 2), ([2, 3, 5, 7, 11, 13], 1, 84, 12)):
        cx, cy = sd_table(rows, teeth, L)
        dsd = cy - cx                          # SD wants >= 0 at every k
        dh = np.cumsum(cy) - np.cumsum(cx)     # H wants >= 0 at every k
        print(f"rows {rows[0]}..{rows[-1]}, {teeth} teeth, L={L}: P(Y<=k)-P(X<=k) at k={k}: {dsd[k]:+.4f}; least over k {dsd.min():+.4f} at k={int(dsd.argmin())};"
              f" partial sums at k={k}: {dh[k]:+.5f}; least {dh.min():+.5f} at k={int(dh.argmin())};"
              f" k=0: {dsd[0]:+.5f}; last partial sum (mean) {dh[L - 1]:+.5f}")


# ---------------------------------------------------------------- B4
def R_two(rows, j):
    r = Fraction(1)
    for p in rows:
        if j % p == 0:
            nu = 2
        elif (3 * j - 1) % p == 0 or (3 * j + 1) % p == 0:
            nu = 3
        else:
            nu = 4
        r *= Fraction(p * (p - nu), (p - 2) * (p - 2))
    return r


def R_one(rows, j):
    r = Fraction(1)
    for p in rows:
        r *= Fraction(p, p - 1) if j % p == 0 else Fraction(p * (p - 2), (p - 1) * (p - 1))
    return r


def part_b4():
    print("== B4: the mean law M1 ==")
    # exact, whole period, small machines
    for q in (5, 7, 11, 13):
        rows = [p for p in P2 if p <= q]
        P = math.prod(rows)
        S, best, zeros = Fraction(0), None, []
        for j in range(1, P + 1):
            S += R_two(rows, j) - 1
            if S > 0:
                print("   ABOVE ZERO", q, j, S)
            if S == 0:
                zeros.append(j)
            elif best is None or S > best[0]:
                best = (S, j)
        print(f"two teeth 5..{q}, exact, every L of the period {P}: zeros at L = {zeros}; largest below zero {float(best[0]):.6f} at L={best[1]}")
    for q in (17, 19, 23):
        rows = [p for p in P2 if p <= q]
        P = math.prod(rows)
        R = np.ones(P + 1)
        for p in rows:
            a = s51.a_of(p)
            g = p * (p - 4) / ((p - 2) * (p - 2))
            R *= g
            R[0::p] *= (p - 2) / (p - 4)
            R[a::p] *= (p - 3) / (p - 4)
            R[p - a::p] *= (p - 3) / (p - 4)
        S = np.cumsum(R[1:] - 1)
        j = int(np.argmax(S[:-1]))
        d = math.prod(1 - 2 / p for p in rows)
        print(f"two teeth 5..{q}, every L of the period {P}: largest S(L), L < P: {S[j]:.6f} at L={j + 1}; S(P)={S[-1]:.2e};"
              f" least {S.min():.4f} against -(1/d - 1) = {-(1 / d - 1):.4f} [{time.time() - T0:.0f}s]")
        del R, S
    # every prime to 60,001: L <= q (owner) and L <= 20,000
    Q, LM = 60001, 60001
    pr = [int(p) for p in primes_to(Q) if p >= 5]
    A = np.ones(LM + 1)
    beta = 1.0
    jj = np.arange(1, LM + 1)
    top_own, top_ext = (-9.0, None, None), (-9.0, None, None)
    top_own_11 = (-9.0, None, None)
    for p in pr:
        a = s51.a_of(p)
        A[p::p] *= (p - 2) / (p - 4)
        A[a::p] *= (p - 3) / (p - 4)
        A[p - a::p] *= (p - 3) / (p - 4)
        beta *= p * (p - 4) / ((p - 2) * (p - 2))
        S = beta * np.cumsum(A[1:]) - jj
        i = int(np.argmax(S[:p]))
        if S[i] > top_own[0]:
            top_own = (float(S[i]), p, i + 1)
        if p >= 11 and S[i] > top_own_11[0]:
            top_own_11 = (float(S[i]), p, i + 1)
        P = math.prod([x for x in P2 if x <= p]) if p <= 13 else None
        Sx = S[:20000].copy()
        if P is not None:
            Sx[P - 1::P] = -9.0          # the multiples of the period, where S = 0
            if p == 7:
                Sx[6::35] = -9.0         # L = 7 mod 35, exact zero (hand value)
            if p == 11:
                n_pos_11 = int((Sx > 1e-9).sum())
                Sx[76::385] = -9.0       # L = 77 mod 385, the exception found by the exact scan
        i2 = int(np.argmax(Sx))
        if Sx[i2] > top_ext[0]:
            top_ext = (float(Sx[i2]), p, i2 + 1)
    print(f"two teeth, primes 5..{pr[-1]}, L <= q: largest S(L) = {top_own[0]:.2e} at q={top_own[1]}, L={top_own[2]}; from q = 11 on:"
          f" {top_own_11[0]:.5f} at q={top_own_11[1]}, L={top_own_11[2]}")
    print(f"two teeth, primes 5..{pr[-1]}, every L <= 20,000 (the exact zeros of q <= 13 set aside): largest S(L) = {top_ext[0]:.6f}"
          f" at q={top_ext[1]}, L={top_ext[2]}; q = 11: {n_pos_11} lengths L <= 20,000 above zero, all L = 77 mod 385"
          f" [{time.time() - T0:.0f}s]")
    # one tooth: closed form against the definition, and the owner's run
    for q in (5, 7, 11, 13):
        rows = [p for p in P1 if p <= q]
        P = math.prod(rows)
        divs = [1]
        for p in rows:
            divs += [x * p for x in divs]
        S = Fraction(0)
        for L in range(1, min(P, 3000) + 1):
            S += R_one(rows, L) - 1
            f = Fraction(0)
            for dd in divs:
                if dd % 2:
                    continue
                phi = math.prod(p - 1 for p in rows if dd % p == 0)
                B = math.prod(Fraction((p - 1) ** 2 - 1, (p - 1) ** 2) for p in rows if dd % p)
                f -= Fraction(dd, phi * phi) * B * Fraction(L % dd, dd)
            assert f == S, (q, L)
    print("one tooth, rows 2..5 to 2..13: S(L) equal to the closed form of C1 at every L <= min(P, 3000), exact fractions")
    pr1 = [int(p) for p in primes_to(3000)]
    LM = 3000
    ev = np.arange(1, LM + 1)
    A = np.where(ev % 2 == 0, 2.0, 0.0)
    beta, best = 1.0, (-9.0, None, None)
    best2 = {}
    for p in pr1[1:]:
        A[p - 1::p] *= (p - 1) / (p - 2)
        beta *= 1 - 1 / ((p - 1) * (p - 1))
        S = np.cumsum(beta * A - 1)
        i = int(np.argmax(S[:p]))
        if p >= 5 and S[i] > best[0]:
            best = (float(S[i]), p, i + 1)
        for key, hi in (("L <= 6q + 40", min(LM, 6 * p + 40)), ("L <= 3000", LM)):
            Pp = math.prod(x for x in pr1 if x <= p) if p <= 7 else None
            Sy = S[:hi].copy()
            if Pp is not None:
                Sy[Pp - 1::Pp] = -9.0
            i = int(np.argmax(Sy))
            if p >= 5 and Sy[i] > best2.get(key, (-9.0,))[0]:
                best2[key] = (float(Sy[i]), p, i + 1)
    print(f"one tooth, primes 5..{pr1[-1]}, 1 <= L <= q: largest S(L) = {best[0]:.4f} at q={best[1]}, L={best[2]}")
    print(f"   other ranges of L (multiples of the period set aside): {best2}")


# ---------------------------------------------------------------- distributions
def part_d(cache):
    print("== distributions of X_L ==")
    jobs = [(1, q) for q in (2, 3, 5, 7, 11, 13, 17, 19)] + [(2, q) for q in (5, 7, 11, 13, 17, 19, 23)]
    for teeth, q in jobs:
        path = os.path.join(cache, f"s52_dist_{teeth}_{q}.npy")
        if os.path.exists(path):
            continue
        rows = [p for p in (P1 if teeth == 1 else P2) if p <= q]
        P, op = open_array(rows, teeth)
        ext = np.concatenate((op, op[:LMAX])) if P > LMAX else np.tile(op, LMAX // P + 2)[:P + LMAX]
        cs = np.concatenate(([0], np.cumsum(ext, dtype=np.int32)))
        H = np.zeros((LMAX + 1, LMAX + 1), dtype=np.int64)
        for L in range(1, LMAX + 1):
            X = cs[L:L + P] - cs[:P]
            H[L, :L + 1] = np.bincount(X, minlength=L + 1)[:L + 1]
        np.save(path, H)
        print(f"teeth {teeth}, rows to {q}: P={P} saved [{time.time() - T0:.0f}s]")


def load(cache, teeth, q):
    rows = [p for p in (P1 if teeth == 1 else P2) if p <= q]
    P = math.prod(rows)
    A = math.prod(p - teeth for p in rows)
    return rows, P, A, np.load(os.path.join(cache, f"s52_dist_{teeth}_{q}.npy"))


def gf_value(H, P, L, z):
    """E z^X at the length L for an array z."""
    k = np.arange(L + 1)
    return (H[L, :L + 1][None, :] * z[:, None] ** k[None, :]).sum(axis=1) / P


def part_b5(cache):
    print("== B5: GF on the grids and the integer certificate ==")
    zlo = np.arange(40) / 40
    zhi = 1 + 3 * np.arange(1, 41) / 40
    for teeth, qs in ((1, (2, 3, 5, 7, 11, 13, 17, 19)), (2, (5, 7, 11, 13, 17, 19, 23))):
        for q in qs:
            rows, P, A, H = load(cache, teeth, q)
            d = A / P
            worst_lo, worst_hi, exc = (9.0, None), (9.0, None), 0
            for L in range(1, LMAX + 1):
                for z, tag in ((zlo, 0), (zhi, 1)):
                    v = gf_value(H, P, L, z)
                    b = (1 - d + d * z) ** L
                    rel = (b - v) / b
                    exc += int((rel < -1e-11).sum())
                    i = int(rel.argmin())
                    if tag == 0 and rel[i] < worst_lo[0]:
                        worst_lo = (float(rel[i]), (L, float(z[i])))
                    if tag == 1 and rel[i] < worst_hi[0]:
                        worst_hi = (float(rel[i]), (L, float(z[i])))
            # the integer certificate
            Lc = 46 if teeth == 1 else 10
            neg, tight = [], (None, None)
            for L in range(1, Lc + 1):
                cb = ca = 0
                c = 0
                for i in range(L + 1):
                    cb += math.comb(L, i) * A ** i * (P - A) ** (L - i)
                    ca += int(H[L, i]) * P ** (L - 1)
                    c += cb - ca
                    if i <= L - 2 and c < 0:
                        neg.append((L, i))
                assert c == 0 and cb == ca == P ** L
            print(f"teeth {teeth}, rows to {q}: GF exceptions {exc} over L = 1..{LMAX}; least (bound - value)/bound: z<1 {worst_lo[0]:.2e} at"
                  f" (L, z) = {worst_lo[1]}; z>1 {worst_hi[0]:.2e} at {worst_hi[1]}; certificate L <= {Lc}: negative coefficients {len(neg)} {neg[:6]}")
    print(f"[{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- C3
def part_c3(cache):
    print("== C3: the row with a shared phase ==")
    zs = np.array([0.0, 0.25, 0.5, 0.75])
    for teeth, tops in ((1, (5, 7, 11, 13, 17, 19)), (2, (7, 11, 13, 17, 19))):
        plist = P1 if teeth == 1 else P2
        for r in tops:
            qM = plist[plist.index(r) - 1]
            rowsM, PM, AM, HM = load(cache, teeth, qM)
            rows, P, A, H = load(cache, teeth, r)
            d = A / P
            a = s51.a_of(r) if teeth == 2 else None
            free = 2 * r if teeth == 1 else min(a, r - a)           # SH = 0 for L <= free
            first_hi = 4 * r if teeth == 1 else r                   # the first shared range ends here
            eps = teeth * (1 - zs) / r
            w = zs + eps
            g1 = g2 = 0.0
            g3 = 9.0
            pos = np.zeros(4, dtype=int)
            cells = np.zeros(4, dtype=int)
            top_ratio = (-9.0, None)
            top_pair = (-9.0, None)
            pair_cells = pair_over = 0
            lines = []
            for L in range(1, 6 * r + 40 + 1):
                k = np.arange(L + 1)
                pm = HM[L, :L + 1] / PM
                e_new = gf_value(H, P, L, zs)
                e_w = gf_value(HM, PM, L, w)
                d3 = e_new - e_w
                room = (1 - d * (1 - zs)) ** L - e_w
                with np.errstate(divide="ignore", invalid="ignore"):
                    zk = zs[:, None] ** k[None, :]
                    zk1 = np.where(k[None, :] >= 1, zs[:, None] ** np.maximum(k - 1, 0)[None, :], 0.0)
                    zk2 = np.where(k[None, :] >= 2, zs[:, None] ** np.maximum(k - 2, 0)[None, :], 0.0)
                IS = (pm[None, :] * (w[:, None] ** k[None, :] - zk - eps[:, None] * k[None, :] * zk1)).sum(axis=1)
                IS2 = (pm[None, :] * (eps[:, None] ** 2 * (k * (k - 1) / 2)[None, :] * zk2)).sum(axis=1)
                SH = d3 + IS
                if L <= free:
                    g1 = max(g1, float(np.abs(SH).max()))
                else:
                    cells += 1
                    pos += d3 > 1e-15
                    for i in range(4):
                        if room[i] > 1e-300 and d3[i] / room[i] > top_ratio[0]:
                            top_ratio = (float(d3[i] / room[i]), (L, float(zs[i])))
                    if L <= first_hi:
                        for i in range(4):
                            if IS2[i] > 1e-300:
                                pair_cells += 1
                                rt = float(SH[i] / IS2[i])
                                pair_over += rt > 1 + 1e-9
                                if rt > top_pair[0]:
                                    top_pair = (rt, (L, float(zs[i])))
                if teeth == 1:
                    g2 = max(g2, abs(float(SH[0])))
                g3 = min(g3, float((room - d3).min()))
                if L in (free + 1, free + 2, 2 * free + 1, first_hi, first_hi + 1, 3 * r, 6 * r, 6 * r + 40):
                    lines.append((L, [f"{x:+.3e}" for x in d3], [f"{x:.3e}" for x in room], [f"{x:.3e}" for x in SH], [f"{x:.3e}" for x in IS]))
            print(f"teeth {teeth}, top row {r} on rows to {qM}: SH = 0 for L <= {free}; gate g1 largest |SH| there {g1:.1e};"
                  + (f" gate g2 largest |SH| at z = 0 {g2:.1e};" if teeth == 1 else "")
                  + f" gate g3 least Room - D3 {g3:.1e}")
            print(f"   cells beyond (per z = 0, .25, .5, .75): {cells.tolist()}; D3 > 0 at {pos.tolist()}; largest D3/Room {top_ratio[0]:.4f} at (L, z) = {top_ratio[1]};"
                  f" first shared range L <= {first_hi}: E SH / E IS_2 largest {top_pair[0]:.4f} at {top_pair[1]}, above 1 at {pair_over} of {pair_cells}")
            for ln in lines:
                print(f"     L={ln[0]}: D3 {ln[1]} Room {ln[2]} E SH {ln[3]} E IS {ln[4]}")
    print(f"[{time.time() - T0:.0f}s]")


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "C0":
        part_c0()
    elif part == "B1":
        part_b1()
    elif part == "B2":
        part_b2()
    elif part == "B3":
        part_b3()
    elif part == "B4":
        part_b4()
    elif part == "D":
        part_d(sys.argv[2])
    elif part == "B5":
        part_b5(sys.argv[2])
    elif part == "C3":
        part_c3(sys.argv[2])
