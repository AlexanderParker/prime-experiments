"""Session 43: lambda(N) against Stickelberger's parity of the digit polynomial mod p and its factor parity over Z."""
import math
import sys

from sympy import Poly, discriminant, factor_list, factorint, symbols

X = symbols("X")
RUNGS = [5, 7, 11, 13]
NEXTP = {5: 7, 7: 11, 11: 13, 13: 17}


def lam(N):
    return -1 if sum(factorint(N).values()) % 2 else 1


def digits(N, b):
    d = []
    while N:
        d.append(N % b)
        N //= b
    return d  # d[0] least significant


def fpoly(N, b):
    d = digits(N, b)
    return sum(c * X ** i for i, c in enumerate(d)), len(d) - 1, d[-1]


def jacobi(a, p):
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def rZ(f):
    c, fl = factor_list(f)
    return sum(e for g, e in fl if Poly(g, X).degree() > 0)


out_lines = []
for b in (6, 2):
    for y in RUNGS:
        yp = NEXTP[y]
        mem = [N for N in range(y + 1, yp * yp) if N % 6 in (1, 5)]
        objs = {}
        cache = {}
        for N in mem:
            f, n, lead = fpoly(N, b)
            D = int(discriminant(f, X)) if n >= 1 else 1
            cache[N] = (f, n, lead, D)
        names = [f"A_{p}" for p in (3, 5, 7, 11)] + ["B"]
        res = {nm: {"agree": [], "disagree": [], "undef": []} for nm in names}
        for N in mem:
            f, n, lead, D = cache[N]
            L = lam(N)
            for p in (3, 5, 7, 11):
                nm = f"A_{p}"
                if n < 1 or lead % p == 0 or D % p == 0:
                    res[nm]["undef"].append(N)
                    continue
                v = (-1) ** n * jacobi(D, p)
                res[nm]["agree" if v == L else "disagree"].append(N)
            v = (-1) ** rZ(f)
            res["B"]["agree" if v == L else "disagree"].append(N)
        line = []
        for nm in names:
            r = res[nm]
            sd = min(r["disagree"]) if r["disagree"] else None
            line.append(f"{nm}: agree {len(r['agree'])}, disagree {len(r['disagree'])}, undefined {len(r['undef'])}, "
                        f"smallest disagreement {sd}")
            out_lines.append(f"base {b}, rung {y}, {nm}: agree {r['agree']}; disagree {r['disagree']}; undefined {r['undef']}")
        # B on primes
        primes_bad = [N for N in res["B"]["disagree"] if lam(N) == -1 and sum(factorint(N).values()) == 1]
        print(f"base {b}, rung {y} (members {len(mem)}): " + "; ".join(line) + f"; B disagreements at primes {primes_bad}",
              flush=True)
open("C:/dev/clean/work/Y/s43_sets.txt", "w").write("\n".join(out_lines) + "\n")
