"""Session 110, A (the first run compared the kernels alone and gave 33 mismatches: classes where an odd prime of the square parts w, v divides q carry symbol 0 in the full form; corrected below): S109 table in full (P2); the family reads itself (P3).

G(n) (shape r = 2, pairs 4 * 3^b + eps) by two forms:
  reduced (session 108): Jacobi symbols of R, L at q via reciprocity, depending on 3^b mod odd parts of 3n -+ 1;
  kernel form (this session): k in [0, P) good iff (alpha | Q_k) = -1 and (gamma | Q_k) = -eps, Q_k = 4 * 3^k + eps,
  alpha, gamma the squarefree kernels of A = 3n + 1, B = 3n - 1."""
from math import isqrt, lcm
from sympy import isprime, jacobi_symbol, factorint
from sympy.ntheory import n_order

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def split2(m):
    e = 0
    while m % 2 == 0:
        m //= 2
        e += 1
    return e, m


def jac_reduced(x, b, sgn):
    e, m = split2(x)
    q8 = (4 * pow(3, b, 8) + sgn) % 8
    j2 = 1 if q8 in (1, 7) else -1
    val = j2 ** e
    if m > 1:
        qm = (4 * pow(3, b, m) + sgn) % m
        s = -1 if (m % 4 == 3 and q8 % 4 == 3) else 1
        val *= s * jacobi_symbol(qm, m)
    return val


def good_reduced(n, b):
    R, L = 6 * n + 2, 6 * n - 2
    if jac_reduced(R, b, 1) == 1 and jac_reduced(L, b, 1) == 1:
        return True
    return jac_reduced(R, b, -1) == 1 and jac_reduced(L, b, -1) == -1


def good_kernel_eps(al, ga, k):
    for eps in (1, -1):
        Q = 4 * 3 ** k + eps
        if jacobi_symbol(al, Q) == -1 and jacobi_symbol(ga, Q) == -eps:
            return eps
    return 0


def kernel(x):
    k = 1
    for p, e in factorint(x).items():
        if e % 2:
            k *= p
    return k


def good_kernel(al, ga, k):
    for eps in (1, -1):
        Q = 4 * 3 ** k + eps
        if jacobi_symbol(al, Q) == -1 and jacobi_symbol(ga, Q) == -eps:
            return True
    return False


bases = [n for n in range(1, 10 ** 5 + 1) if isprime(6 * n - 1) and isprime(6 * n + 1)]
nonsq = [n for n in bases if isqrt(3 * n + 1) ** 2 != 3 * n + 1]
say(f"P2: twin bases n <= 10^5: {len(bases)}; non-square: {len(nonsq)}")
least = {}
leastn = {}
for n in nonsq:
    b = 2
    while not good_reduced(n, b):
        b += 1
    least[b] = least.get(b, 0) + 1
    leastn[n] = b
say(f"P2: least good b (b >= 2), full table: {dict(sorted(least.items()))}; total {sum(least.values())}")
say(f"P2: n = 17372 least good b = {leastn.get(17372)}; bases with least b >= 24: "
    f"{sorted((n, b) for n, b in leastn.items() if b >= 24)}")

mis = 0
mis2 = 0
checked = 0
class0 = 0
admiss_bad = 0
for n in nonsq:
    A, B = 3 * n + 1, 3 * n - 1
    _, mp = split2(A)
    _, mm = split2(B)
    P = lcm(n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
    if P > 4000:
        continue
    al, ga = kernel(A), kernel(B)
    if al % 3 != 1 or ga % 3 != 2:
        admiss_bad += 1
    checked += 1
    # reduced form over one full period of b (b = P .. 2P - 1 covers every class, all b >= 1)
    gr = {b % P for b in range(P, 2 * P) if good_reduced(n, b)}
    oa = 1
    for p in factorint(al):
        if p != 2:
            oa = lcm(oa, n_order(3, p))
    for p in factorint(ga):
        if p != 2:
            oa = lcm(oa, n_order(3, p))
    gk = {k for k in range(P) if good_kernel(A, B, k)}
    wv = [p for p in factorint(A * B) if p != 2 and (A * B) % (p * p) == 0]
    gk2 = {k for k in range(P) if any(
        jacobi_symbol(al, 4 * 3 ** (k % oa) + e) == -1 and jacobi_symbol(ga, 4 * 3 ** (k % oa) + e) == -e
        and all((4 * pow(3, k, p) + e) % p for p in wv) for e in (1, -1))}
    if gk2 != gk:
        mis2 += 1
    if gr != gk:
        mis += 1
        if mis <= 5:
            say(f"  mismatch n={n} P={P} reduced {sorted(gr)[:10]} kernel {sorted(gk)[:10]}")
    if 0 in gr:
        class0 += 1
say(f"P3: bases checked (P <= 4000): {checked}; mismatches reduced vs small-member form (full A, B): {mis}; kernel form with the square-part classes removed vs small-member form: {mis2}; class 0 good at: {class0}; "
    f"kernels with alpha != 1 mod 3 or gamma != 2 mod 3: {admiss_bad}")
with open("session110_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
