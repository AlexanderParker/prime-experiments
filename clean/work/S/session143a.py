"""Session 143, the filter check: two computations behind the filter's two key clauses.

F-a (the window is not shared by the blocked model): for j = 1..5 and every column y >= 1 with 3^j | y and
6y + 1 < F_j^2, "both members all-deep at j" iff "both members prime". The twin columns counted are the window twins.
F-b (depth without its ceiling is shared): for k = 1, 2, the centers M = 6y with 3^k | y, both members all-deep at k,
not twin, members above F_k^2, M < 10^5. Printed in full.
All-deep at j: every prime factor p has p = +-1 mod N_j, N_j = 2 * 3^(j+1). Factorizations complete (sympy).
"""
from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session143a_out.txt"


def N(j):
    return 2 * 3 ** (j + 1)


def F(j):
    return N(j) - 1


def alldeep(m, j):
    return all(p % N(j) in (1, N(j) - 1) for p in factorint(m))


def fstr(m):
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factorint(m).items()))


def main():
    out = []
    pr = out.append
    pr("# Session 143, filter check (session143a.py)")
    pr("")
    pr("## F-a: columns y >= 1 with 3^j | y and 6y + 1 < F_j^2: both members all-deep at j iff both prime")
    pr("| j | F_j | columns read | both all-deep | both prime | exceptions | window twin columns y |")
    pr("|---|---|---|---|---|---|---|")
    for j in range(1, 6):
        step = 3 ** j
        y = step
        nread = nd = np_ = ex = 0
        tw = []
        while 6 * y + 1 < F(j) ** 2:
            a, b = 6 * y - 1, 6 * y + 1
            d = alldeep(a, j) and alldeep(b, j)
            p = isprime(a) and isprime(b)
            nread += 1
            nd += d
            np_ += p
            ex += (d != p)
            if p:
                tw.append(y)
            y += step
        tws = ", ".join(str(t) for t in tw)
        pr(f"| {j} | {F(j)} | {nread} | {nd} | {np_} | {ex} | {tws} |")
    pr("")
    pr("## F-b: centers M = 6y < 10^5, 3^k | y, both members all-deep at k, not twin, both members > F_k^2")
    for k in (1, 2):
        pr(f"### k = {k} (F_k = {F(k)}, F_k^2 = {F(k) ** 2})")
        pr("| y | M | M - 1 | M + 1 |")
        pr("|---|---|---|---|")
        cnt = 0
        y = 3 ** k
        while 6 * y < 10 ** 5:
            a, b = 6 * y - 1, 6 * y + 1
            if a > F(k) ** 2 and alldeep(a, k) and alldeep(b, k) and not (isprime(a) and isprime(b)):
                pr(f"| {y} | {6 * y} | {a} = {fstr(a)} | {b} = {fstr(b)} |")
                cnt += 1
            y += 3 ** k
        pr(f"rows: {cnt}")
        pr("")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:14]))


if __name__ == "__main__":
    main()
