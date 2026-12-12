"""Session 139, second check: the depth of the slot gears (DP, DT), windows k = 1..4.

depth d(g) of a gear g: the largest j >= 0 with g = +-1 mod N_j = 2 * 3^(j+1) (j = v_3(g^2 - 1) - 1).
DP: in every floor-stop slot of level k the least depth is attained by at least two gears (with multiplicity).
DT: floor stops of least depth k - 1 against the floor-cell families A1..A4 of session139b.
Also: the same reading for third-kind slots (A times the big gear B) and the strata of floor stops by least depth.
"""
from sympy import factorint, isprime, primerange

OUT = "C:/dev/clean/work/S/session139c_out.txt"


def Nk(k):
    return 2 * 3 ** (k + 1)


def depth(g):
    v = 0
    m = g * g - 1
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def main():
    out = []
    pr = out.append
    pr("# Session 139, second check: the depth of the slot gears")
    pr("")
    for k in (1, 2, 3, 4):
        N, F = Nk(k), Nk(k) - 1
        a = 2 * 3 ** k
        cells = {-(a - 1) * (a + 1), -(2 * a - 1) * (2 * a + 1), (a - 1) * (2 * a - 1), (a + 1) * (2 * a + 1)}
        pr(f"## level {k} (N_k = {N}, F_k = {F})")
        pr("")
        pr("| r | slot | kind | gears with depth (multiplicity) | least depth | times attained | DP holds | floor cell |")
        pr("|---|---|---|---|---|---|---|---|")
        exc = 0
        strata = {}
        top_noncell = []
        cell_lowdepth = []
        third_exc = 0
        nfl = nth = 0
        for r in primerange(5, F * F):
            if r % N not in (1, N - 1):
                continue
            rs = r if r % 6 == 1 else -r
            s = 2 - rs
            if isprime(abs(s)):
                continue
            fz = factorint(abs(s))
            kind = "floor" if all(p < F for p in fz) else "third"
            gl = sorted((depth(p), p) for p, e in fz.items() for _ in range(e))
            dmin = gl[0][0]
            times = sum(1 for d, p in gl if d == dmin)
            ok = times >= 2
            iscell = s in cells
            if kind == "floor":
                nfl += 1
                if not ok:
                    exc += 1
                strata[dmin] = strata.get(dmin, 0) + 1
                if dmin == k - 1 and not iscell:
                    top_noncell.append(r)
                if iscell and dmin != k - 1:
                    cell_lowdepth.append(r)
            else:
                nth += 1
                if not ok:
                    third_exc += 1
            if k <= 3 or kind == "floor":
                pr(f"| {r} | {s} | {kind} | {' '.join(f'{p}:{d}' for d, p in gl)} | {dmin} | {times} | {ok} | "
                   f"{iscell} |")
        pr("")
        pr(f"level {k}: floor stops {nfl}, DP exceptions {exc}; third kind {nth} (third-kind rows printed only for "
           f"k <= 3), least depth attained once: {third_exc}")
        pr(f"level {k}: floor stops by least depth: {dict(sorted(strata.items()))}")
        pr(f"level {k}: least depth k - 1 outside the floor cells: {top_noncell}; floor cells of smaller least depth: "
           f"{cell_lowdepth}")
        pr("")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(l for l in out if l.startswith("level")))


if __name__ == "__main__":
    main()
