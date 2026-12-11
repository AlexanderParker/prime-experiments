"""Session 119d: the power law (K80 power_level). For a twin base n' = c * 3^j (3 does not divide c, j >= 1) and a member
q = 6n' + e, the group holding the tower root u of X = 6n (F_q* for e = +1, the norm-one torus for e = -1) has order
6n' = c * 2 * 3^(j+1). Then q is a row of n at a level 1..j iff u^(2 * 3^(j+1)) = 1 and u^6 != 1, i.e. iff u is a
c-th power in that cyclic group, other than a root of order dividing 6. Tested here with Lucas values (u^m = 1 iff
V_m(X) = 2 mod q), independently of the T-iteration of session119c.py, on every pair (n <= 300 twin base, n' <= 10^7).
Also: the edges by the 3-free part c of n', and the twin bases n' that carry the most edges."""
import time
from sympy import isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def lucV(c, m, d):
    a, b = 2 % d, c % d
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - c) % d, (b * b - 2) % d
        else:
            a, b = (a * a - 2) % d, (a * b - c) % d
    return a


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


t0 = time.time()
bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
N = 10 ** 7
L = 6 * N + 2
sieve = bytearray([1]) * (L + 1)
sieve[0] = sieve[1] = 0
for i in range(2, int(L ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
twin3 = [m for m in range(3, N + 1, 3) if sieve[6 * m - 1] and sieve[6 * m + 1]]
exc = checks = 0
byc = {}
carry = {}
for m in twin3:
    j = v3(m)
    c = m // 3 ** j
    E = 2 * 3 ** (j + 1)
    for q in (6 * m - 1, 6 * m + 1):
        for n in bases:
            if n >= m:
                break
            checks += 1
            X = 6 * n
            power = lucV(X, E, q) == 2 and lucV(X, 6, q) != 2
            cc = X % q
            it = False
            for k in range(1, j + 1):
                cc = (cc * cc * cc - 3 * cc) % q
                if cc == 1 or cc == q - 1:
                    it = True
                    break
            if power != it:
                exc += 1
            if it:
                byc[c] = byc.get(c, 0) + 1
                carry.setdefault(m, set()).add(n)
say(f"power law: {checks} (base, member) checks with n < n' <= {N}; Lucas test vs T-iteration exceptions {exc}  "
    f"[{round(time.time() - t0)} s]")
say("edges by the 3-free part c of n' (c <= 40; the c-th power has index c in a group of order c * 2 * 3^(j+1)):")
for c in sorted(byc):
    if c <= 40:
        say(f"  c = {c}: {byc[c]} edges")
say(f"  c > 40: {sum(v for c, v in byc.items() if c > 40)} edges")
say("the 12 twin bases n' <= 10^7 carrying the most edges from the 55 bases (n', 3-free part c, v3, bases below n' "
    "covered / bases below n')")
for m in sorted(carry, key=lambda m: -len(carry[m]))[:12]:
    below = sum(1 for n in bases if n < m)
    say(f"  n' = {m}: c = {m // 3 ** v3(m)}, v3 = {v3(m)}, covered {len(carry[m])} / {below}")
with open("session119d_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
