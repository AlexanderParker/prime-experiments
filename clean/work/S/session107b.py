"""Session 107, P5: the tooth set of a twin gear is a Dickson image.

For every twin member q = 6n' + eps <= 3000 with a = v_3(n') >= 1, r = n' / 3^a:
teeth = residues x with T^k(x) = +-1 (mod q) for some 1 <= k <= a.
H_eps = residues y with (y^2 - 4 | q) = eps, together with +-2. D_r(y) = V_r(y) (Lucas V, degree r).
Prediction: teeth together with +-1, +-2 equal D_r(H_eps) as sets; 0 mismatches."""
from sympy import isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def v3(x):
    v = 0
    while x % 3 == 0:
        x //= 3
        v += 1
    return v


def lucV(P, m, q):
    if m == 0:
        return 2 % q
    a, b = 2 % q, P % q
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


tested = mism = 0
ex = []
for q in range(5, 3001):
    if not isprime(q):
        continue
    if q % 6 == 5 and isprime(q + 2):
        eps, n2 = -1, (q + 1) // 6
    elif q % 6 == 1 and isprime(q - 2):
        eps, n2 = 1, (q - 1) // 6
    else:
        continue
    a = v3(n2)
    if a < 1:
        continue
    r = n2 // 3 ** a
    teeth = set()
    for x in range(q):
        y = x
        for k in range(1, a + 1):
            y = (y * y * y - 3 * y) % q
            if y == 1 or y == q - 1:
                teeth.add(x)
                break
    lhs = teeth | {1, q - 1, 2, q - 2}
    half = set()
    for y in range(q):
        d = (y * y - 4) % q
        if d == 0:
            half.add(y)
            continue
        c = pow(d, (q - 1) // 2, q)
        if (c == 1 and eps == 1) or (c == q - 1 and eps == -1):
            half.add(y)
    rhs = {lucV(y, r, q) for y in half}
    tested += 1
    if lhs != rhs:
        mism += 1
        ex.append((q, a, r, len(lhs), len(rhs)))
    elif len(ex) < 0:
        pass
    if tested <= 8:
        say(f"  q={q} eps={eps} n'={n2} a={a} r={r} teeth={len(teeth)} (3^(a+1)-3={3 ** (a + 1) - 3}) "
            f"|D_r(H)|={len(rhs)}")
say(f"P5: twin members q <= 3000 with a >= 1: {tested}; mismatches teeth + {{+-1, +-2}} vs D_r(H_eps): {mism} {ex[:5]}")
with open("session107b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
