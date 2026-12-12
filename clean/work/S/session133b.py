"""Session 133, line S: aligned centers 18w (w = 1..60) and their images under the tower, ray and doubling steps.

Every factorization is complete (sympy.factorint, no limit). The script states in its output if any is capped.
"""
from math import gcd

import numpy as np
from sympy import factorint, isprime


def T(x):
    return x ** 3 - 3 * x


def v3(n):
    n = abs(n)
    c = 0
    while n and n % 3 == 0:
        n //= 3
        c += 1
    return c


def fac(n):
    return factorint(abs(n))


def fstr(f):
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))


def depth(q):
    return v3(q * q - 1) - 1


def level(M):
    """Largest k with every prime of M^2 - 1 deep at k (q >= 5). None if some prime < 5."""
    ps = set(fac(M - 1)) | set(fac(M + 1))
    if any(q < 5 for q in ps):
        return None
    return min(depth(q) for q in ps)


def aligned(M, k):
    L = level(M)
    return L is not None and L >= k


def twin(M):
    return isprime(M - 1) and isprime(M + 1)


def F(k):
    return 6 * 3 ** k - 1


def roots_mod(M, k=1):
    """Number of X mod M^2 - 1 with T^k(X) = M mod M^2 - 1 (k = 1 only, vectorized)."""
    n = M * M - 1
    X = np.arange(n, dtype=np.int64)
    t = (X * X) % n
    t = (t * X) % n
    t = (t - 3 * X) % n
    return int(np.count_nonzero(t == (M % n)))


def omega(n):
    return len(fac(n))


out = []
P = out.append
P("Session 133 check. Centers M = 18w, w = 1..60. Factorizations complete (sympy factorint, no cap).")
P("")
P("Table A: every center. level = min over primes q of M^2 - 1 of v_3(q^2 - 1) - 1; cap = v_3(M) - 1.")
P("| w | M | M - 1 | M + 1 | v_3(M) | cap | level | aligned 1 | twin | roots mod M^2-1 | 3^omega |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
aligned_list = []
r2_exc = 0
r3_exc = 0
for w in range(1, 61):
    M = 18 * w
    L = level(M)
    a1 = aligned(M, 1)
    tw = twin(M)
    cap = v3(M) - 1
    # R2: aligned at k implies 3^(k+1) | M; twin has level exactly cap
    if L is not None and L > cap:
        r2_exc += 1
    if tw and L != cap:
        r2_exc += 1
    nr = roots_mod(M, 1)
    om = omega(M * M - 1)
    pred = 3 ** om if a1 else 0
    if nr != pred:
        r3_exc += 1
    P(f"| {w} | {M} | {fstr(fac(M - 1))} | {fstr(fac(M + 1))} | {v3(M)} | {cap} | {L} | "
      f"{'yes' if a1 else 'no'} | {'yes' if tw else 'no'} | {nr} | {pred if a1 else '-'} |")
    if a1:
        aligned_list.append(M)
P("")
P(f"R1: aligned at level 1: {len(aligned_list)} centers, w = {[M // 18 for M in aligned_list]}")
P(f"    twin among them: w = {[M // 18 for M in aligned_list if twin(M)]}")
P(f"    composite among them: w = {[M // 18 for M in aligned_list if not twin(M)]}")
P(f"    twin centers among all 60: w = {[w for w in range(1, 61) if twin(18 * w)]}")
P(f"R2 exceptions (level > v_3(M) - 1, or twin with level != v_3(M) - 1): {r2_exc}")
P(f"R3 exceptions (root count != 3^omega at aligned, != 0 elsewhere): {r3_exc}")
P("")

steps = [("tower T(M)", T), ("ray 3M", lambda M: 3 * M), ("doubling M^2", lambda M: M * M)]
summary = {}
for name, c in steps:
    P(f"Table B ({name}): images of the aligned centers.")
    P("| M | C | C - 1 | C + 1 | v_3(C) | level(C) | aligned 1 | aligned 2 | twin | gcd(C^2-1, M^2-1) | C+1 < F_k^2 at k=level |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    n1 = n2 = ntw = ncop = 0
    for M in aligned_list:
        C = c(M)
        L = level(C)
        a1 = aligned(C, 1)
        a2 = aligned(C, 2)
        tw = twin(C)
        g = gcd(C * C - 1, M * M - 1)
        win = (L is not None) and (C + 1 < F(L) ** 2)
        n1 += a1
        n2 += a2
        ntw += tw
        ncop += (g == 1)
        P(f"| {M} | {C} | {fstr(fac(C - 1))} | {fstr(fac(C + 1))} | {v3(C)} | {L} | "
          f"{'yes' if a1 else 'no'} | {'yes' if a2 else 'no'} | {'yes' if tw else 'no'} | {g} | {'yes' if win else 'no'} |")
    summary[name] = (n1, n2, ntw, ncop)
    P(f"{name}: aligned 1: {n1}, aligned 2: {n2}, twin: {ntw}, coprime supports: {ncop} of {len(aligned_list)}")
    P("")

# Doubling structure: left member of M^2 is M^2 - 1, deep at k iff M aligned at k
exc = 0
for M in aligned_list:
    C = M * M
    if (C - 1) != (M - 1) * (M + 1):
        exc += 1
    # deep of left member at k equals aligned M at k, for k = 0..4
    left_ps = set(fac(C - 1))
    for k in range(5):
        dl = all(depth(q) >= k for q in left_ps)
        if dl != aligned(M, k):
            exc += 1
P(f"Doubling check (left member = (M-1)(M+1); its depth equals the alignment of M at k = 0..4): {exc} exceptions")

# Prime M^2 + 1 with 9 | M is 1 mod 3^(2 v_3(M))
for M in aligned_list:
    if isprime(M * M + 1):
        P(f"  M = {M}: M^2 + 1 = {M * M + 1} prime, depth {depth(M * M + 1)}, 2 v_3(M) - 1 = {2 * v3(M) - 1}")
P("")

# Tower support identity: T(M)^2 - 1 = 3 + (M^2 - 1)^2 (M^2 - 4); ray: (3M)^2 - 1 = 9(M^2 - 1) + 8
exc = 0
for w in range(1, 61):
    M = 18 * w
    if T(M) ** 2 - 1 != 3 + (M * M - 1) ** 2 * (M * M - 4):
        exc += 1
    if (3 * M) ** 2 - 1 != 9 * (M * M - 1) + 8:
        exc += 1
P(f"Identities (tower square, ray square) over all 60: {exc} exceptions")
P("")

# Kernel instance for the tower: M = 72 aligned at 1 (twin), T(72) not aligned at 2
M = 72
C = T(M)
P(f"Instance: M = 72, level {level(M)}. T(72) = {C}. T(72) - 1 = {fstr(fac(C - 1))}; T(72) + 1 = {fstr(fac(C + 1))}")
for q in sorted(set(fac(C - 1)) | set(fac(C + 1))):
    P(f"  q = {q}: q mod 27 = {q % 27}, depth {depth(q)}")
P("")
P("Factorization cap: none (every factorization above is complete).")

text = "\n".join(out) + "\n"
with open("session133b_out.txt", "w", encoding="utf-8") as fh:
    fh.write(text)
print(text)
