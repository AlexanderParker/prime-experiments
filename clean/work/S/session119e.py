"""Session 119e: independent check of the edges that close the 6 bases.
- Residue edges (session119c): 38 -> 78732 (level 9), 137 -> 9565938 (level 14), 213 -> 78732 (level 9),
  247 -> 177390 (level 5). Check: the twin pair 6n' -+ 1 is prime, the row q divides T^k(6n) -+ 1 (computed mod q by
  pow-free iteration), 3^k | n', q > 6n + 2.
- Level-4 edges (session119b, stage 80 bits): 170, plus leg, row 1880922890151089117; 172, minus leg, a 30-digit row,
  recovered here by FLINT factor_smooth(80) on the cofactor left after the four known rows."""
from sympy import isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def check(n, n2, k, q):
    c = 6 * n % q
    for _ in range(k):
        c = T(c) % q
    side = '-' if c == 1 else ('+' if c == q - 1 else None)
    ok = (isprime(6 * n2 - 1) and isprime(6 * n2 + 1) and q in (6 * n2 - 1, 6 * n2 + 1)
          and side is not None and n2 % 3 ** k == 0 and q > 6 * n + 2)
    say(f"  {n} -> {n2}: row {q} at level {k}, leg {side}; twin pair {6 * n2 - 1}, {6 * n2 + 1}; 3^{k} | n': "
        f"{n2 % 3 ** k == 0}; verified {ok}")


say("residue edges")
for (n, n2, k, q) in [(38, 78732, 9, 472393), (137, 9565938, 14, 57395629), (213, 78732, 9, 472391),
                      (247, 177390, 5, 1064339)]:
    check(n, n2, k, q)

say("level-4 edges")
Y = T(T(T(T(6 * 170))))
p = 1880922890151089117
ps = p if p % 6 == 1 else -p
n2 = (p + 1) // 6 if p % 6 == 5 else (p - 1) // 6
say(f"  170: p = {p}; p | T^4(1020) + 1: {(Y + 1) % p == 0}; p prime {isprime(p)}; mirror {abs(2 - ps)} prime "
    f"{isprime(abs(2 - ps))}; n' = {n2}, 81 | n': {n2 % 81 == 0}; p > R: {p > 6 * 170 + 2}")
import flint
Y = T(T(T(T(6 * 172))))
rest = Y - 1
for r in (2917, 181277, 4693303, 1019970354830689):
    while rest % r == 0:
        rest //= r
fs = [(int(a), int(e)) for a, e in flint.fmpz(rest).factor_smooth(80)]
for a, e in fs:
    if isprime(a) and a < 10 ** 40:
        aps = a if a % 6 == 1 else -a
        m2 = (a + 1) // 6 if a % 6 == 5 else (a - 1) // 6
        say(f"  172: p = {a} ({len(str(a))} digits); p | T^4(1032) - 1: {(Y - 1) % a == 0}; mirror {abs(2 - aps)} "
            f"prime {isprime(abs(2 - aps))}; n' = {m2}, 81 | n': {m2 % 81 == 0}; p > R: {a > 6 * 172 + 2}")
    elif not isprime(a):
        say(f"  172: remaining cofactor CAP: {len(str(a))}-digit composite")
with open("session119e_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
