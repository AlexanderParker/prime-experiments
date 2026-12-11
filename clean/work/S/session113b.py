"""Session 113b: the side law of a gear at a level leg, as registered and with the sides read from the order law.

Order law (K58 order_law_N, order_law_N'): q | T^k(X) + 1 iff ord(u) = 3^(k+1) (odd); q | T^k(X) - 1 iff
ord(u) = 2 * 3^(k+1). In the cyclic group G of order q - eps holding u, X + 2 = u^(-1) (u + 1)^2 is a square mod q iff u
is a square in G. Corrected law: plus leg: (X + 2 | q) = 1 always; minus leg: (X + 2 | q) = -1 iff 4 does not divide
q - eps. The registered law had the two legs swapped."""
from sympy import isprime, jacobi_symbol, factorint, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
PR = list(primerange(5, 10 ** 6))
rows = reg_exc = cor_exc = v2one = 0
table = {}
for n in bases:
    X = 6 * n
    R = X + 2
    y = X
    for k in (1, 2, 3):
        y = T(y)
        M = 3 ** (k + 1)
        adm = [q for q in PR if q % M in (1, M - 1)]
        for s, leg in ((-1, y - 1), (1, y + 1)):
            fs = sorted(factorint(leg).keys()) if k == 1 else [q for q in adm if leg % q == 0]
            for q in fs:
                eps = 1 if q % M == 1 else -1
                rq = jacobi_symbol(R, q)
                rows += 1
                one = (q - eps) % 4 == 2
                v2one += one
                if one:
                    reg_ok = (rq == 1) == (s == -1)
                    cor_ok = (rq == 1) == (s == 1)
                else:
                    reg_ok = cor_ok = rq == 1
                reg_exc += not reg_ok
                cor_exc += not cor_ok
                key = ('+' if s == 1 else '-', 'v2=1' if one else 'v2>=2', rq)
                table[key] = table.get(key, 0) + 1
say(f"factor rows levels 1..3: {rows}; rows with 4 not dividing q - eps: {v2one}")
say(f"registered side law exceptions: {reg_exc}; corrected side law exceptions: {cor_exc}")
say("table (leg side, 2-part of q - eps, (X+2|q)) -> rows:")
for key in sorted(table):
    say(f"  {key}: {table[key]}")
with open("session113b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
