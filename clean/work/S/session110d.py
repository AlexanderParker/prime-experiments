"""Session 110, D: shape r = 4 exactly at the square bases, gears above the base only (q > 6n + 2).

session110c.py section 3 compared all primes q = 8 * 3^b + eps (b <= 80) with every square base, including gears below
6n + 2; it found 1 disagreement among 104. Here: the disagreement printed, and the comparison restricted to q > 6n + 2.
Edge at shape r = 4: u^(N/4) = 1, read as V_(N/4)(6n) = 2 mod q. Prediction from (e): (B | q) = eps and the character
of 2 + w s (s^2 = 2) equal to 1."""
from math import isqrt
from sympy import jacobi_symbol, isprime, sqrt_mod

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def lucV(P, m, q):
    a, b = 2 % q, P % q
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


sq = [n for n in range(1, 3000) if isqrt(3 * n + 1) ** 2 == 3 * n + 1 and isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin square bases n < 3000: {sq}")
agree = dis = 0
hits = {}
for b in range(1, 81):
    for e in (1, -1):
        q = 8 * 3 ** b + e
        if not isprime(q):
            continue
        N = q - e
        s = sqrt_mod(2, q)
        for n in sq:
            w = isqrt(3 * n + 1)
            edge = lucV(6 * n, N // 4, q) == 2
            pred = jacobi_symbol(3 * n - 1, q) == e and jacobi_symbol((2 + w * s) % q, q) == 1
            if edge != pred:
                say(f"  disagreement: n={n} q={q} (b={b}, eps={e}) edge={edge} pred={pred} above base: {q > 6 * n + 2} "
                    f"q | B: {(3 * n - 1) % q == 0} q | w: {w % q == 0}")
            if q <= 6 * n + 2:
                continue
            agree += edge == pred
            dis += edge != pred
            if edge:
                hits.setdefault(n, []).append((b, e))
say(f"gears above the base: agree {agree}, disagree {dis}")
say(f"collected (b, eps): { {k: hits[k] for k in sorted(hits)} }")
with open("session110d_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
