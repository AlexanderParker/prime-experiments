"""Session 53: the recursion of T through any row, any range (B3), checked by direct count in integers.

T'_k = (easy-row formula) + (1/r) { d'(L - k) V_k - [d'(L - 2k) + k + 1] V_(k+1) + k (1 - d') V_(k+2) },
V_j = the mean over the windows of M of the number of (phase c of r, pair of openings struck by c) with
X - b = j, b = the openings struck by c between the two of the pair.
"""
import math
import sys

import session51 as s51
import session52 as s52
import session53 as s53


def check(teeth, M, r, Lmax):
    P, op = s52.open_array(M, teeth)
    A = math.prod(p - teeth for p in M)
    opl = [bool(v) for v in op]
    a = s51.a_of(r) if teeth == 2 else None
    R = sorted(M + [r])
    PR, opR = s52.open_array(R, teeth)
    oR = [bool(v) for v in opR]
    cells = diff = shared_cells = 0
    for L in range(1, Lmax + 1):
        cM = [0] * (L + 2)
        Vt = [0] * (L + 6)
        for x in range(P):
            ops = [i for i in range(L) if opl[(x + i) % P]]
            X = len(ops)
            cM[X] += 1
            for c in range(r):
                if teeth == 1:
                    hit = [i for i in ops if (x + i - c) % r == 0]
                else:
                    hit = [i for i in ops if (x + i - c) % r in (0, a)]
                m = len(hit)
                for i in range(m - 1):                  # i openings struck by c between the two: (m - 1 - i) pairs
                    Vt[X - i] += m - 1 - i
        while len(cM) > 1 and cM[-1] == 0:
            cM.pop()
        cR = [0] * (L + 2)
        for x in range(PR):
            cR[sum(1 for i in range(L) if oR[(x + i) % PR])] += 1
        while len(cR) > 1 and cR[-1] == 0:
            cR.pop()
        f = s53.easy_formula(cM, L, P, A, r, teeth)
        tr = s53.TT(cR, L, PR, A * (r - teeth)) + [0] * (len(f) + 2)
        A2 = A * (r - teeth)
        for k in range(1, len(cM)):
            sh = A2 * (L - k) * Vt[k] - (A2 * (L - 2 * k) + (k + 1) * P * r) * Vt[k + 1] + k * (P * r - A2) * Vt[k + 2]
            cells += 1
            shared_cells += sh != 0
            diff += f[k] + sh != tr[k]
    print(f"teeth {teeth}, M = {M}, r = {r}, L <= {Lmax}: {cells} cells, shared term not zero at {shared_cells}, differences {diff}")


if __name__ == "__main__":
    check(1, [2, 3, 5], 7, 70)
    check(1, [2, 3, 5], 11, 60)
    check(1, [3, 5], 7, 40)
    check(2, [5], 7, 40)
    check(2, [5, 7], 11, 45)
    check(2, [5, 7], 13, 45)
