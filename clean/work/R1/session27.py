"""Session 27, T1: the universal island (Y1). Longest island run of a home-open column."""
import math
import sys

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

ISP = sieve(200000)
PR = [int(x) for x in np.nonzero(ISP)[0]]


def Ps(s):
    r = 1
    for k in PR:
        if 5 <= k <= s:
            r *= k
    return r


def leg(a, k):
    a %= k
    if a == 0:
        return 0
    return 1 if pow(a, (k - 1) // 2, k) == 1 else -1


def jacobi(a, n):
    """Jacobi symbol (a/n), n odd positive."""
    a %= n
    res = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


for s in (7, 11, 13, 17, 19):
    PS = Ps(s)
    half = (PS - 1) // 2
    ii = np.arange(-half, half + 1, dtype=np.int64)
    home = np.ones(len(ii), dtype=bool)
    for k in PR:
        if k > s:
            break
        if k < 5:
            continue
        home &= ((6 * ii + 1) % k != 0) & ((6 * ii - 1) % k != 0)
    sd = np.zeros(len(ii), dtype=bool)
    a = 1
    while (a * a - 1) // 6 <= half:
        if a % 6 in (1, 5) and math.gcd(a, PS) == 1:
            sd[(1 - a * a) // 6 + half] = True
        a += 1
    alive = home & ~sd
    rows = [k for k in PR if k > s]
    run = 0
    last_alive = None
    for k in rows:
        qr = np.full(k, -1, dtype=np.int64)
        for c in range(1, k):
            qr[c * c % k] = 1
        qr[0] = 0
        isl = (qr[(-(6 * ii + 1)) % k] != 1) & (qr[(-(6 * ii - 1)) % k] != 1)
        nxt = alive & isl
        if not nxt.any():
            break_row = k
            break
        alive = nxt
        last_alive = alive.copy()
        run += 1
    K = rows[run - 1] if run else s
    best = [int(v) for v in ii[last_alive]] if last_alive is not None else []
    print(f"s = {s}: P_s = {PS}; root 6 P_s + 1 = {6 * PS + 1}; island run: rows {rows[0]}..{K} ({run} rows), "
          f"ended by row {break_row}; columns surviving to row {K}: {len(best)} (first {best[:6]})")
    # 1b: for the surviving columns, the breaking row's class
    bad = 0
    for i in best[:20]:
        for e in (1, -1):
            A = -(6 * i + e)
            Lk = leg(A, break_row)
            # reciprocity check: for odd prime k not dividing A, (A/k) from the Jacobi symbol (k/|A|) etc.
            if A % break_row:
                aa = abs(A)
                sgn = -1 if A < 0 else 1
                # write A = sgn * 2^v * m, m odd
                v = 0
                m = aa
                while m % 2 == 0:
                    m //= 2
                    v += 1
                r = 1
                if sgn == -1 and break_row % 4 == 3:
                    r = -r
                if v % 2 == 1 and break_row % 8 in (3, 5):
                    r = -r
                if m > 1:
                    j = jacobi(break_row, m)
                    if (m % 4 == 3) and (break_row % 4 == 3):
                        j = -j
                    r *= j
                bad += r != Lk
        Ls = [leg(-(6 * i + 1), break_row), leg(-(6 * i - 1), break_row)]
        print(f"   column i = {i}: members' constants -(6i+1) = {-(6 * i + 1)}, -(6i-1) = {-(6 * i - 1)}; at row {break_row} "
              f"the Legendre symbols are {Ls}; row {break_row} mod 4|6i+1| = {break_row % (4 * abs(6 * i + 1))}, "
              f"mod 4|6i-1| = {break_row % (4 * abs(6 * i - 1))}")
    print(f"   reciprocity against direct Legendre at the breaking row: mismatches {bad}")
