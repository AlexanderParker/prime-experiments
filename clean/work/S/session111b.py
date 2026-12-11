"""Session 111, B (P6): the part at l = 5 has no congruence form.

Bases n = 1, 2, 3, 5, 7. Primes q' = 1 mod 30 (a gear 6n' + 1 whose torus order q' - 1 has the factor 5) with
(AB | q') = 1 (the half, split case), 6n + 2 < q' < 10^7. Part at l = 5: u_n is a 5th power in F_q'^*, read as
V_((q' - 1)/5)(6n) = 2 mod q'. Residue classes of q' mod 60 AB (this fixes q' mod 4AB, mod 3 and mod 5, so every
quadratic character of A, B, AB and the class of q' mod 5). Prediction: both values in every class with >= 20 primes.
Control: the half itself, (AB | q'), is constant on the classes (it is the selection)."""
from sympy import jacobi_symbol

LIM = 10 ** 7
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


sieve = bytearray([1]) * (LIM + 1)
sieve[0] = sieve[1] = 0
for i in range(2, int(LIM ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
for n in (1, 2, 3, 5, 7):
    AB = 9 * n * n - 1
    M = 60 * AB
    cls = {}
    for q in range(31, LIM + 1, 30):
        if not sieve[q] or q <= 6 * n + 2 or jacobi_symbol(AB, q) != 1:
            continue
        fifth = lucV(6 * n, (q - 1) // 5, q) == 2
        cls.setdefault(q % M, [0, 0])[0 if fifth else 1] += 1
    big = [k for k, v in cls.items() if sum(v) >= 20]
    one = [k for k in big if 0 in cls[k]]
    tot = [sum(v[0] for v in cls.values()), sum(v[1] for v in cls.values())]
    say(f"n={n} AB={AB}: classes of q' mod {M} holding primes: {len(cls)}; with >= 20 primes: {len(big)}; one-valued: "
        f"{len(one)} {one}; 5th power yes / no totals {tot}, share yes {tot[0] / sum(tot):.4f}")
with open("session111b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
