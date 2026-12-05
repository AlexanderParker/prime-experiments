"""R.1.2 numeric check of the three-tooth law, R.1.3 the three-tooth machine, R.1.4 window table.

uv run --no-project --with numpy python three_tooth.py
"""
import sys
import numpy as np

sys.path.insert(0, "C:/dev/primes/research/tools")
from gearcol_field import GearcolTwin as Twin  # noqa: E402


def sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    s[4::2] = False
    for i in range(3, int(n ** 0.5) + 1, 2):
        if s[i]:
            s[i * i :: 2 * i] = False
    return s


def primes_upto(n):
    return [int(x) for x in np.nonzero(sieve(n))[0]]


def c_h(h):
    return (h + 1) // 6 if h % 6 == 5 else (h - 1) // 6


def teeth(h):
    if h in (2, 3):
        return {0}
    u = pow(6, -1, h)
    return {0, u, h - u}


def main():
    N = 10 ** 6
    isp = sieve(6 * N + 2)
    P = primes_upto(int((6 * N + 1) ** 0.5) + 1)

    # ---- R.1.2 statement A, every gear h <= 2000, every residue
    badA = 0
    for h in primes_upto(2000):
        T = teeth(h)
        if h >= 5:
            assert T == {0, c_h(h), h - c_h(h)}, h
            assert len(T) == 3
        for p in range(h):
            lhs = (p * (6 * p - 1) * (6 * p + 1)) % h == 0
            badA += lhs != (p in T)
    print("R.1.2 A: mismatches over gears <= 2000, all residues:", badA)

    # ---- R.1.2 statement B, 7 <= p <= 10^6
    badB = 0
    for p in range(7, N + 1):
        lhs = bool(isp[p] and isp[6 * p - 1] and isp[6 * p + 1])
        v = p * (6 * p - 1) * (6 * p + 1)
        rhs = True
        for h in P:
            if h * h > 6 * p + 1:
                break
            if v % h == 0:
                rhs = False
                break
        badB += lhs != rhs
    print("R.1.2 B: mismatches for 7 <= p <= 10^6:", badB)

    # ---- R.1.3 the machine: period, openings, mirror, home; gate the twin's field
    T = Twin(n0=0, nn=420, ngears=4, q=7)
    F = T.field("gearcol3")
    for h, row in zip(F.rows, F.M):
        hit = sorted({int(n) % h for n, m in zip(T.n, row) if m > 0})
        assert set(hit) == teeth(h), (h, hit)
    print("gate: twin field gearcol3 rows 2,3,5,7 strike residues", [sorted(teeth(h)) for h in F.rows])
    for Q in (5, 7, 11, 13, 17):
        gears = [h for h in primes_upto(Q)]
        per = 1
        for h in gears:
            per *= h
        x = np.arange(2 * per)
        struck = np.zeros(2 * per, dtype=bool)
        for h in gears:
            for r in teeth(h):
                struck |= (x % h) == r
        opn = ~struck
        pred = 2
        for h in gears:
            if h >= 5:
                pred *= h - 3
        # least period: smallest d | per with pattern shift-invariant
        least = min(d for d in range(1, per + 1) if per % d == 0 and np.array_equal(opn[:per], opn[d : d + per]))
        mir0 = all(opn[k] == opn[(-k) % per] for k in range(per))
        mirh = all(opn[k] == opn[(per - k) % per] for k in range(per))  # about per/2
        print(f"Q={Q}: period {per}, least period {least}, openings/period {int(opn[:per].sum())}"
              f" (pred {pred}), mirror about 0 {mir0}, about Q#/2 {mirh}, home p=0 open {bool(opn[0])},"
              f" first openings {np.nonzero(opn[:per])[0][:8].tolist()}")
    # home: which rows strike p = 1, -1, and no p != 0 escapes forever
    print("rows striking p = 1:", [h for h in primes_upto(50) if 1 % h in teeth(h)])

    # ---- R.1.4 window table
    print("q, H=isqrt(6q+1), rows, period H#, window ((q+1)/6, q], length, openings/period, open in window (acting), open (fixed rows <=H)")
    for q in (7, 11, 13, 101):
        H = int((6 * q + 1) ** 0.5)
        rows = primes_upto(H)
        per = 1
        for h in rows:
            per *= h
        lo = (q + 1) // 6 + 1
        win = list(range(lo, q + 1))
        opp = 2
        for h in rows:
            if h >= 5:
                opp *= h - 3
        acting = [p for p in win if p >= 2 and isp[p] and isp[6 * p - 1] and isp[6 * p + 1]]
        fixed = [p for p in win if all(p % h not in teeth(h) for h in rows)]
        print(q, H, rows, per, (lo, q), len(win), opp, acting, fixed)


if __name__ == "__main__":
    main()
