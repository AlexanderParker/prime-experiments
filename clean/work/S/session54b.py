"""Session 54: the recursion of D through any row at any range (B4), checked by direct count in integers.

Window of M: the columns x .. x+L-1 and the next column x+L. O = the openings of the window, X = |O|,
Y = 1 when the next column is open. The row r at the phase c strikes the columns n = c (mod r);
m_c = the openings of the window it strikes; c* = the phase that strikes the next column; m* = m_(c*).
  Pi_c(j) = sum over i = 0..m_c-2 of (m_c - 1 - i) [X - i = j]     (the shared strikes of the phase c)
  V_j  = E_M[ sum over c of Pi_c(j) ],   VY_j = E_M[ Y sum over c != c* of Pi_c(j) ],   mu_j = E_M[ Y m*; X = j ]
  D'_k = (1 - (k+2)/r) D_k + ((k+1)/r) D_(k+1) + d (k+1) a_(k+1) / r^2
         + (1/r) { VY_(k+2) - VY_(k+1) - mu_(k+1) - d' (V_(k+2) - V_(k+1)) },   d' = d (1 - 1/r).
"""
import math
from fractions import Fraction

import session52 as s52


def tallies(M, r, L):
    P, op = s52.open_array(M, 1)
    A = math.prod(p - 1 for p in M)
    opl = [bool(v) for v in op]
    c = [0] * (L + 4)
    y = [0] * (L + 4)
    V = [0] * (L + 6)
    VY = [0] * (L + 6)
    mu = [0] * (L + 6)
    for x in range(P):
        cls = [0] * r
        X = 0
        for i in range(L):
            if opl[(x + i) % P]:
                X += 1
                cls[(x + i) % r] += 1
        Y = opl[(x + L) % P]
        cstar = (x + L) % r
        c[X] += 1
        if Y:
            y[X] += 1
            mu[X] += cls[cstar]
        for cc in range(r):
            m = cls[cc]
            for i in range(m - 1):
                V[X - i] += m - 1 - i
                if Y and cc != cstar:
                    VY[X - i] += m - 1 - i
    return P, A, c, y, V, VY, mu


def dd(c, y, P, A, L):
    out = []
    C = Y = 0
    for k in range(L + 3):
        C += c[k]
        Y += y[k]
        out.append(P * Y - A * C)
    return out


def direct(R, L):
    P, op = s52.open_array(R, 1)
    opl = [bool(v) for v in op]
    c = [0] * (L + 4)
    y = [0] * (L + 4)
    X = sum(opl[i % P] for i in range(L))
    for x in range(P):
        c[X] += 1
        if opl[(x + L) % P]:
            y[X] += 1
        X += opl[(x + L) % P] - opl[x % P]
    return c, y


def parts(M, r, L):
    """D'_k (P r)^2 by the recursion: (easy part, shared part) for k = 0..L-1, and the direct value."""
    P, A, c, y, V, VY, mu = tallies(M, r, L)
    D = dd(c, y, P, A, L)
    easy = [r * (r - k - 2) * D[k] + (k + 1) * r * D[k + 1] + A * (k + 1) * c[k + 1] for k in range(L)]
    shared = [r * P * (VY[k + 2] - VY[k + 1] - mu[k + 1]) - A * (r - 1) * (V[k + 2] - V[k + 1]) for k in range(L)]
    cR, yR = direct(sorted(M + [r]), L)
    DR = dd(cR, yR, P * r, A * (r - 1), L)
    return P, A, D, easy, shared, DR, (c, y, V, VY, mu)


def check(M, r, Lmax):
    cells = diff = sh = 0
    for L in range(1, Lmax + 1):
        P, A, D, easy, shared, DR, _ = parts(M, r, L)
        for k in range(L):
            cells += 1
            sh += shared[k] != 0
            diff += easy[k] + shared[k] != DR[k]
    print(f"case ({M}, {r}), L <= {Lmax}: {cells} cells, shared term not zero at {sh}, differences {diff}")


def show(M, r, L, ks):
    P, A, D, easy, shared, DR, (c, y, V, VY, mu) = parts(M, r, L)
    sc = (P * r) ** 2
    print(f"case ({M}, {r}), L = {L}: D_k of M, the easy part, the shared part and D'_k of M + r (values)")
    for k in ks:
        print(f"  k = {k}: D_k = {D[k] / P ** 2:+.3e}, D_(k+1) = {D[k + 1] / P ** 2:+.3e}, easy part "
              f"{easy[k] / sc:+.3e}, shared part {shared[k] / sc:+.3e}, D'_k = {DR[k] / sc:+.3e}; "
              f"mu_(k+1) = {Fraction(mu[k + 1], P)}, VY_(k+1), VY_(k+2) = {Fraction(VY[k + 1], P)}, "
              f"{Fraction(VY[k + 2], P)}, V_(k+1), V_(k+2) = {Fraction(V[k + 1], P)}, {Fraction(V[k + 2], P)}")


if __name__ == "__main__":
    check([2, 3, 5], 7, 70)
    check([2, 3, 5], 11, 60)
    check([2, 3], 5, 40)
    check([2, 3, 5, 7], 11, 50)
    check([3, 5], 7, 40)
    show([2, 3, 5, 7], 11, 30, [5, 6, 7, 8])
    show([2, 3, 5], 7, 14, [0, 1, 2, 3])
    show([2, 3, 5, 7], 11, 22, [0, 1, 2, 3, 4])


def lemma_k_check():
    """Lemma K on small cases, exact fractions: P(all struck) >= (1 - delta e^s)^v - P(S_v > s)."""
    import itertools
    from math import exp, log
    for U, V in (([7, 11, 13], [0, 1, 2]), ([11, 13, 17], [0, 2, 3, 7]), ([7, 11, 13, 17], [0, 1, 3, 4])):
        assert all((a - b) % p for p in U for a in V for b in V if a != b)
        v = len(V)
        tot = 0
        cover = 0
        Sd = {}
        for ph in itertools.product(*[range(p) for p in U]):
            w = 1
            tot += w
            struck = [any((c - f) % p == 0 for p, f in zip(U, ph)) for c in V]
            cover += all(struck)
            S = sum(-log(1 - 1 / p) for p, f in zip(U, ph) if any((c - f) % p == 0 for c in V))
            Sd[S] = Sd.get(S, 0) + 1
        delta = math.prod(1 - 1 / p for p in U)
        worst = None
        for s in [i / 50 for i in range(0, 60)]:
            if delta * exp(s) >= 1:
                break
            tail = sum(n for S, n in Sd.items() if S > s) / tot
            room = cover / tot - ((1 - delta * exp(s)) ** v - tail)
            worst = room if worst is None else min(worst, room)
        print(f"lemma K, rows {U}, columns {V}: P(all struck) = {Fraction(cover, tot)} = {cover / tot:.6f}, "
              f"(1 - delta)^v = {(1 - delta) ** v:.6f}, least of P - [(1 - delta e^s)^v - P(S > s)] over s: {worst:+.6f}")


if __name__ == "__main__":
    lemma_k_check()
