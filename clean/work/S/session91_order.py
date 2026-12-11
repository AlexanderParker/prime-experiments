"""Session 91: which levels of X's orbit a row p meets, against the order of u (X = u + 1/u) mod p.
Claim: p | T_k(X) - 1 iff ord(u) = 2 * 3^(k+1); p | T_k(X) + 1 iff ord(u) = 3^(k+1); level 0 is X -+ 1 itself."""
from sympy import isprime, primerange

def T(x):
    return x ** 3 - 3 * x

def order(X, p):
    a, b = 2 % p, X % p          # V_0, V_1
    for m in range(1, 2 * p + 3):
        if b == 2 % p:
            return m
        a, b = b, (X * b - a) % p
    return None

exc = 0
cells = 0
met = 0
for n in [n for n in range(1, 200) if isprime(6 * n - 1) and isprime(6 * n + 1)]:
    X = 6 * n
    for p in primerange(5, 2500):
        o = order(X, p)
        x = X
        for k in range(0, 8):
            cells += 1
            l = (x - 1) % p == 0
            r = (x + 1) % p == 0
            if l != (o == 2 * 3 ** (k + 1)) or r != (o == 3 ** (k + 1)):
                exc += 1
            met += l or r
            x = T(x) % (p * 3 ** 20)
print(f"order law: cells {cells}, meetings {met}, exceptions {exc}")
