"""Session 128: deep numbers and deep twins of a scale, and the tower values among them.

N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
deep of scale j: every prime factor p has p >= 5 and p = +-1 mod N_j (equivalently 3^(j+1) | p -+ 1, p odd).
deep twin of scale j: M - 1 and M + 1 both deep of scale j.
Factorizations are complete (smallest-prime-factor sieve to LIM).
"""
import sys

import numpy as np

out = open(sys.argv[1], "w", encoding="utf-8")
out2 = open(sys.argv[2], "w", encoding="utf-8")  # the scale-2 list of P4, kept in its own file (size)


def pr(*a):
    print(*a, file=out)


LIM = 7890482 + 10
spf = np.zeros(LIM + 1, dtype=np.int32)
for p in range(2, int(LIM ** 0.5) + 1):
    if spf[p] == 0:
        block = spf[p * p::p]
        block[block == 0] = p
spf_l = spf.tolist()


def factor(m):
    m = abs(m)
    f = {}
    while m > 1:
        p = spf_l[m] or m
        while m % p == 0:
            f[p] = f.get(p, 0) + 1
            m //= p
    return f


def fstr(m):
    f = factor(m)
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items())) or "1"


def N(j):
    return 6 * 3 ** j


def is_deep(m, j):
    n = N(j)
    return all(p >= 5 and (p % n == 1 or p % n == n - 1) for p in factor(m))


def T(x):
    return x ** 3 - 3 * x


def Tj(x, j):
    for _ in range(j):
        x = T(x)
    return x


def is_prime(m):
    return m > 1 and factor(m) == {m: 1}


# ---------- G4 check and the tower values ----------
pr("# G4 check: positive X in 3Z, X <= 30, j = 1..3: T^j(X) + 1 < F_j^2 ?")
for j in range(1, 4):
    F = N(j) - 1
    hits = [X for X in range(3, 31, 3) if Tj(X, j) + 1 < F * F]
    pr(f"j={j} F_j^2={F * F} X with T^j(X)+1 < F_j^2: {hits} values {[Tj(X, j) for X in hits]}")

# ---------- Part 2: the deep twins of scales 1 and 2 below F_j^4 ----------
for j in (1, 2):
    n, F = N(j), N(j) - 1
    B = F ** 4
    tower = {}
    for X in range(1, 10 ** 6):
        v = Tj(X, j)
        if v + 1 >= B:
            break
        tower[v] = X
    rows = []
    for w in range(1, B // n + 1):
        M = n * w
        if M + 1 >= B:
            break
        if is_deep(M - 1, j) and is_deep(M + 1, j):
            win = M + 1 < F * F
            comp = not (is_prime(M - 1) and is_prime(M + 1))
            rows.append((M, w, win, comp, tower.get(M)))
    pr(f"# deep twins of scale {j} (N = {n}, F = {F}) with M + 1 < F^4 = {B}: {len(rows)}")
    pr(f"# window (M + 1 < F^2 = {F * F}): {sum(r[2] for r in rows)}; composite member: {sum(r[3] for r in rows)}; "
       f"exact tower values T^{j}(X): {sum(r[4] is not None for r in rows)}")
    pr(f"# tower values T^{j}(X) below F^4, X >= 1: " + ", ".join(f"X={X}:{v}" for v, X in sorted(tower.items())))
    pr("M | w | M - 1 | M + 1 | window | composite | tower X")
    for M, w, win, comp, X in rows:
        pr(f"{M} | {w} | {fstr(M - 1)} | {fstr(M + 1)} | {'W' if win else '-'} | {'C' if comp else '-'} | "
           f"{X if X is not None else '-'}")

# ---------- P1: least deep twin of scales 1..5 ----------
pr("# P1: least positive deep twin of scale j")
for j in range(1, 6):
    n, F = N(j), N(j) - 1
    w = 1
    while True:
        M = n * w
        if M + 1 > LIM:
            pr(f"j={j} none below {LIM}")
            break
        if is_deep(M - 1, j) and is_deep(M + 1, j):
            pr(f"j={j} M={M} = {n}*{w} | {fstr(M - 1)} | {fstr(M + 1)} | F^2={F * F} | "
               f"{'window' if M + 1 < F * F else 'outside'}")
            break
        w += 1

# ---------- P4: open below the floor but not a deep twin, scale 1 (full) and scale 2 ----------
for j in (1, 2):
    n, F = N(j), N(j) - 1
    B = F ** 4
    rows = []
    for w in range(1, B // n + 1):
        M = n * w
        if M + 1 >= B:
            break
        op = all(not (5 <= p < F) for p in factor(M - 1)) and all(not (5 <= p < F) for p in factor(M + 1))
        if op and not (is_deep(M - 1, j) and is_deep(M + 1, j)):
            rows.append(M)
    pr(f"# P4: scale {j}: centers M = {n}w, M + 1 < {B}, open below the floor F = {F} but not deep twins: {len(rows)}")
    for M in rows:
        line = f"{M} | {fstr(M - 1)} | {fstr(M + 1)} | {'window' if M + 1 < F * F else 'outside'}"
        print(line, file=out if j == 1 else out2)
    if j == 2:
        pr(f"# (scale-2 list printed in full in the second output file)")

# ---------- G3a check: every deep m < 20000 divides one leg T^j(6n) -+ 1 ----------
for j in (1, 2):
    bad, cnt, comp, both = 0, 0, 0, 0
    for m in range(5, 20000):
        if not is_deep(m, j):
            continue
        cnt += 1
        if not is_prime(m):
            comp += 1
        signs = set()
        for nn in range(m):
            v = 6 * nn % m
            for _ in range(j):
                v = (v * v * v - 3 * v) % m
            if v == 1 % m:
                signs.add(-1)
            if v == (m - 1) % m:
                signs.add(1)
            if len(signs) == 2:
                break
        bad += not signs
        both += len(signs) == 2
    pr(f"# G3a: scale {j}: deep m in [5, 20000): {cnt} ({comp} composite); dividing a leg: {cnt - bad}; "
       f"dividing both a left and a right leg (different bases): {both}; exceptions: {bad}")

# ---------- G3b check: congruence (M^2 - 1) | T^j(X) - M, solved prime power by prime power ----------
def solvable(M, j):
    for target, part in ((1, M - 1), (-1, M + 1)):
        for p, e in factor(part).items():
            q = p ** e
            if not any(Tj(x, j) % q == target % q for x in range(q)):
                return False
    return True


for j in (1, 2):
    lo = []
    for M in range(2, 1200):
        s = solvable(M, j)
        d = is_deep(M - 1, j) and is_deep(M + 1, j)
        if s != d:
            lo.append((M, s, d))
    pr(f"# G3b: scale {j}, M = 2..1199: centers where 'congruence solvable' differs from 'deep twin': {len(lo)}")
    pr("   " + "; ".join(f"M={M} congruence={s} deep={d} 6|M={M % 6 == 0}" for M, s, d in lo))
out.close()
out2.close()
