"""Session 52, reads of the stored distributions after the registered runs (same data, wider grids).

  X   <cache>   the exception of D3 <= 0 at rows 5 + 7 in exact fractions; D3 on the grid of B5 (z = k/40 and
                z = 1 + 3k/40) for every top row; the integer certificate of B5 at every L <= 178
"""
import math
import sys
from fractions import Fraction

import numpy as np

import session51 as s51
import session52 as s52


def exact_d3(cache, teeth, r, L, z):
    plist = s52.P1 if teeth == 1 else s52.P2
    qM = plist[plist.index(r) - 1]
    _, PM, AM, HM = s52.load(cache, teeth, qM)
    _, P, A, H = s52.load(cache, teeth, r)
    w = z + teeth * (1 - z) / r
    e_new = sum(Fraction(int(H[L, k]), P) * z ** k for k in range(L + 1))
    e_w = sum(Fraction(int(HM[L, k]), PM) * w ** k for k in range(L + 1))
    d = Fraction(A, P)
    room = (1 - d * (1 - z)) ** L - e_w
    return e_new - e_w, room


def part_x(cache):
    d3, room = exact_d3(cache, 2, 7, 10, Fraction(3, 4))
    print(f"rows 5 + 7, two teeth, L = 10, z = 3/4, exact: D3 = {d3} = {float(d3):.3e}; Room = {float(room):.3e}; D3/Room = {float(d3 / room):.5f}")
    zlo = np.arange(40) / 40
    zhi = 1 + 3 * np.arange(1, 41) / 40
    for teeth, tops in ((1, (3, 5, 7, 11, 13, 17, 19)), (2, (7, 11, 13, 17, 19, 23))):
        plist = s52.P1 if teeth == 1 else s52.P2
        for r in tops:
            qM = plist[plist.index(r) - 1]
            _, PM, AM, HM = s52.load(cache, teeth, qM)
            _, P, A, H = s52.load(cache, teeth, r)
            d = A / P
            Lhi = min(s52.LMAX, 6 * r + 40)
            out = []
            for z, tag in ((zlo, "z<1"), (zhi, "z>1")):
                w = z + teeth * (1 - z) / r
                pos, cells, top, where = 0, 0, -9.0, None
                poslist = []
                for L in range(1, Lhi + 1):
                    d3 = s52.gf_value(H, P, L, z) - s52.gf_value(HM, PM, L, w)
                    room = (1 - d * (1 - z)) ** L - s52.gf_value(HM, PM, L, w)
                    scale = np.maximum(np.abs(s52.gf_value(HM, PM, L, w)), 1e-300)
                    hit = d3 > 1e-12 * scale
                    cells += len(z)
                    pos += int(hit.sum())
                    for i in np.flatnonzero(hit):
                        ratio = float(d3[i] / room[i]) if room[i] > 0 else float("inf")
                        poslist.append((L, round(float(z[i]), 3), ratio))
                        if ratio > top:
                            top, where = ratio, (L, round(float(z[i]), 3))
                Ls = sorted({e[0] for e in poslist})
                out.append(f"{tag}: D3 > 0 at {pos} of {cells}" + (f", L in {Ls[0]}..{Ls[-1]} ({len(Ls)} lengths), largest D3/Room {top:.4f} at {where}" if pos else ""))
            print(f"teeth {teeth}, top row {r} on rows to {qM}, L <= {Lhi}: " + "; ".join(out))
    # the certificate at every L
    for teeth, qs in ((1, (2, 3, 5, 7, 11, 13, 17, 19)), (2, (5, 7, 11, 13, 17, 19, 23))):
        for q in qs:
            rows, P, A, H = s52.load(cache, teeth, q)
            neg = []
            for L in range(1, s52.LMAX + 1):
                cb = ca = c = 0
                PL1 = P ** (L - 1)
                pw = [A ** i * (P - A) ** (L - i) for i in range(L + 1)]
                for i in range(L + 1):
                    cb += math.comb(L, i) * pw[i]
                    ca += int(H[L, i]) * PL1
                    c += cb - ca
                    if i <= L - 2 and c < 0:
                        neg.append((L, i))
                assert c == 0
            print(f"certificate, teeth {teeth}, rows to {q}, every L <= {s52.LMAX}: negative coefficients {len(neg)} {neg[:8]}")


if __name__ == "__main__":
    part_x(sys.argv[2])
