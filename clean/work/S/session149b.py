"""Session 149, check of tooth_glue (K108) at deep columns that are not twin.

K108: a level-v tower point on the double tooth of y exists iff each member lies under a level-v leg of its sign.
So every column y whose two members are all-deep at v carries an alignment of a left leg with a right leg, twin or
not. Check: the deep non-twin columns of level exactly 1 with 6y + 1 < F_1^3 = 4913 (the band), and the record's
example y = 60 (359 prime, 361 = 19^2): the least double-tooth base of each sign, verified exactly.
Factorizations: sympy factorint, complete, no cap.
Usage: session149b.py -> session149b_out.txt
"""
import os

from sympy import factorint, isprime

from session149a import dt_sets, tv

HERE = os.path.dirname(os.path.abspath(__file__))


def fstr(m):
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factorint(m).items()))


def all_deep(m, N):
    return all(p % N in (1, N - 1) for p in factorint(m))


def main():
    out = ["# Session 149: alignment at deep columns that are not twin (session149b.py)", ""]
    v, N = 1, 18
    out.append("| y | p- | p+ | twin | n''_+ (t_+) | n''_- (t_-) | verified |")
    out.append("|---|---|---|---|---|---|---|")
    for y in range(3, 4913 // 6 + 1, 3):
        if y % 9 == 0:
            continue
        pm, pp = 6 * y - 1, 6 * y + 1
        if not (all_deep(pm, N) and all_deep(pp, N)):
            continue
        twin = isprime(pm) and isprime(pp)
        if twin:
            continue
        Q, plus, minus, _ = dt_sets(y, v)
        cells = []
        ok = True
        for s, lst in ((1, plus), (-1, minus)):
            if not lst:
                cells.append("none")
                ok = False
                continue
            n = lst[0]
            m = tv(6 * n, v) // 6
            ok &= (m - s * y) % Q == 0
            cells.append(f"{n} ({(m - s * y) // Q})")
        out.append(f"| {y} | {pm} = {fstr(pm)} | {pp} = {fstr(pp)} | no | {cells[0]} | {cells[1]} | "
                   f"{'yes' if ok else 'NO'} |")
    open(os.path.join(HERE, "session149b_out.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
