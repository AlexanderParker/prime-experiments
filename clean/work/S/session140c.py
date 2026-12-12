"""Session 140, second check: shapes (H5 (ii)) and the least twin column per lattice level.

A shape of order c at level k: members 1 + e_i N_m w_i of the columns w_i 3^m (m = k - c, 3 not dividing w_i,
1 <= w_i < 3^c, e_i = +-1), two members here; s = their product. SH1: order 1 gives the floor-cell families.
SH2: s = 1 mod N_k for k >= 2c - 1. SH3: walks from r = |2 - s| (when prime) end at level m only at a member column.
LT: the least twin column on each lattice of level e = 0..30.
"""
from itertools import combinations_with_replacement

from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session140c_out.txt"


def Nk(k):
    return 2 * 3 ** (k + 1)


def depth(a):
    m = a * a - 1
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def v3(x):
    v = 0
    while x % 3 == 0:
        x //= 3
        v += 1
    return v


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


_f = {}


def gears(n):
    n = abs(n)
    if n not in _f:
        _f[n] = sorted(factorint(n).items())
    return _f[n]


_w = {}


def walks(p):
    if p in _w:
        return _w[p]
    s = slot(p)
    if isprime(abs(s)):
        res = [(p,)]
    else:
        res = [(p,) + w for g, _ in gears(s) for w in walks(g)]
    _w[p] = res
    return res


def col(p):
    return (1 - rstar(p)) // 6


def shapes(c):
    ws = [w for w in range(1, 3 ** c) if w % 3]
    mem = [(w, e) for w in ws for e in (1, -1)]
    out = []
    for a, b in combinations_with_replacement(mem, 2):
        if (a[0] * a[1] + b[0] * b[1]) % 3 ** c == 0:
            out.append((a, b))
    return out


def main():
    out = []
    pr = out.append
    pr("# Session 140, second check: shapes and lattice twins")
    pr("")
    # SH1
    sh1_exc = 0
    for k in range(1, 15):
        a = 2 * 3 ** k
        fam = sorted([-(a - 1) * (a + 1), -(2 * a - 1) * (2 * a + 1), (a - 1) * (2 * a - 1), (a + 1) * (2 * a + 1)])
        m = k - 1
        got = sorted((1 + e1 * Nk(m) * w1) * (1 + e2 * Nk(m) * w2) for (w1, e1), (w2, e2) in shapes(1))
        if got != fam:
            sh1_exc += 1
    pr(f"SH1: order-1 two-member shapes = the four floor-cell families at k = 1..14: exceptions {sh1_exc}")
    pr(f"order-1 shapes: {shapes(1)}")
    pr("")
    sh2 = sh2e = sh3 = sh3e = 0
    for c in (1, 2, 3):
        pr(f"## Shapes of order {c}: {len(shapes(c))} two-member shapes")
        pr(f"shapes ((w, e), (w, e)): {shapes(c)}")
        pr("")
        pr("| k | m | shape | s | r prime | member columns: prime member, its slot prime (twin column) | walks | end levels (count) | ends at a member column |")
        pr("|---|---|---|---|---|---|---|---|---|")
        for k in range(max(1, 2 * c - 1), 15):
            m = k - c
            if m < 0:
                continue
            for (w1, e1), (w2, e2) in shapes(c):
                mem = [1 + e1 * Nk(m) * w1, 1 + e2 * Nk(m) * w2]
                s = mem[0] * mem[1]
                sh2 += 1
                if (s - 1) % Nk(k):
                    sh2e += 1
                r = abs(2 - s)
                if not isprime(r):
                    continue
                mcol = {abs(w1) * 3 ** m, abs(w2) * 3 ** m}
                info = []
                for x in mem:
                    if isprime(abs(x)):
                        info.append(f"{x}: twin {isprime(abs(2 - x))}")
                    else:
                        info.append(f"{x}: composite")
                ws = walks(r)
                ends = {}
                at_member = 0
                for w in ws:
                    e = depth(w[-1])
                    ends[e] = ends.get(e, 0) + 1
                    if e == m:
                        sh3 += 1
                        if abs(col(w[-1])) in mcol:
                            at_member += 1
                        else:
                            sh3e += 1
                pr(f"| {k} | {m} | ({w1},{e1:+d})({w2},{e2:+d}) | {s} | {r} | {'; '.join(info)} | {len(ws)} | "
                   f"{dict(sorted(ends.items()))} | {at_member} |")
        pr("")
    pr(f"SH2: s = 1 mod N_k: {sh2} shapes, exceptions {sh2e}")
    pr(f"SH3: walks ending at level m: {sh3}, of which not at a member column: {sh3e}")
    pr("")
    pr("## LT: least twin column on the lattice of level e (x = 3^e w, 3 not dividing w)")
    pr("")
    pr("| e | least w | x | pair |")
    pr("|---|---|---|---|")
    for e in range(0, 31):
        w = 1
        while True:
            if w % 3:
                x = 3 ** e * w
                if isprime(6 * x - 1) and isprime(6 * x + 1):
                    pr(f"| {e} | {w} | {x} | ({6 * x - 1}, {6 * x + 1}) |")
                    break
            w += 1
            if w > 10 ** 5:
                pr(f"| {e} | none below 10^5 | | |")
                break
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(l for l in out if l.startswith(("SH", "order"))))


if __name__ == "__main__":
    main()
