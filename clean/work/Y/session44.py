"""Session 44: r(f_N) with content counted, the hidden count h, and the carry test for N = MK, MKL."""
import sys

from sympy import Poly, factor_list, factorint, symbols

X = symbols("X")
RUNGS = [5, 7, 11, 13]
NEXTP = {5: 7, 7: 11, 11: 13, 13: 17}


def Omega(n):
    return sum(factorint(n).values()) if n > 1 else 0


def fpoly(N, b):
    d = []
    while N:
        d.append(N % b)
        N //= b
    return Poly(sum(c * X ** i for i, c in enumerate(d)), X)


def r_of(N, b):
    c, fl = factor_list(fpoly(N, b).as_expr())
    nonconst = [(g, e) for g, e in fl if Poly(g, X).degree() > 0]
    return Omega(abs(int(c))) + sum(e for _, e in nonconst), int(c), nonconst


def carry_free(ps, b):
    prod = Poly(1, X)
    for p in ps:
        prod = prod * fpoly(p, b)
    return all(0 <= int(co) < b for co in prod.all_coeffs())


which = sys.argv[1]
if which == "t1":
    for b in (6, 2):
        for y in RUNGS:
            mem = [N for N in range(y + 1, NEXTP[y] ** 2) if N % 6 in (1, 5)]
            bad = 0
            agree = 0
            hmax = (0, None)
            for N in mem:
                r, c, _ = r_of(N, b)
                h = Omega(N) - r
                bad += h < 0
                lam = -1 if Omega(N) % 2 else 1
                agree += ((-1) ** r) == lam
                if h > hmax[0]:
                    hmax = (h, N)
            print(f"base {b}, rung {y}: members {len(mem)}, r > Omega at {bad}; B agrees {agree}; largest h {hmax}",
                  flush=True)

if which == "t2":
    for b in (6, 2):
        mem = [N for N in range(6, NEXTP[13] ** 2) if N % 6 in (1, 5)]
        for k in (2, 3):
            conv_fail = []
            carry_par = []
            cf_bad = 0
            n = 0
            for N in mem:
                fac = factorint(N)
                if Omega(N) != k:
                    continue
                ps = [p for p, e in fac.items() for _ in range(e)]
                n += 1
                r, c, nonc = r_of(N, b)
                h = k - r
                cf = carry_free(ps, b)
                if cf and h != 0:
                    cf_bad += 1
                if not cf and h == 0:
                    conv_fail.append((N, ps, c, [str(g) for g, e in nonc]))
                if not cf and h % 2 == 1:
                    carry_par.append(N)
            print(f"base {b}, Omega = {k}: members {n}; CF exceptions {cf_bad}; carry with h = 0: {len(conv_fail)}, "
                  f"smallest {conv_fail[:3]}; carry with h odd (parity changed): {len(carry_par)}, smallest "
                  f"{carry_par[:5]}", flush=True)
