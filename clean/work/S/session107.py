"""Session 107: the successor map on twin bases.

Edge n -> n': n' > n twin base, level k >= 1, member q = 6n' + eps of the pair 6n' -+ 1, q | T^k(6n) - delta.
Twin bases n <= 300; twin members q <= 10^6 above 6n + 2. Checks P1-P4, P6-P10 of the pre-registration."""
from sympy import isprime, factorint

LIM = 10 ** 6
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def v3(x):
    x = abs(x)
    v = 0
    while x and x % 3 == 0:
        x //= 3
        v += 1
    return v


def T(x):
    return x * x * x - 3 * x


sieve = bytearray([1]) * (LIM + 3)
sieve[0] = sieve[1] = 0
for i in range(2, int((LIM + 2) ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))

members = []  # (q, eps, n')
for q in range(5, LIM + 1):
    if not sieve[q]:
        continue
    if q % 6 == 5 and sieve[q + 2]:
        members.append((q, -1, (q + 1) // 6))
    elif q % 6 == 1 and sieve[q - 2]:
        members.append((q, 1, (q - 1) // 6))
say(f"twin members q <= 10^6: {len(members)}")

bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(bases)}")


def lucV(P, m, q):
    """V_m(P) mod q, V_0 = 2, V_1 = P, V_{j+1} = P V_j - V_{j-1}."""
    if m == 0:
        return 2 % q
    a, b = 2 % q, P % q  # V_0, V_1 ; invariant (V_j, V_{j+1})
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


def order_u(n, q, N):
    """Order of a root u of u^2 - 6n u + 1, given that it divides N: u^m = 1 iff V_m(6n) = 2 (mod q)."""
    m = N
    for p in factorint(N):
        while m % p == 0 and lucV(6 * n, m // p, q) == 2:
            m //= p
    return m


edges = []
p1 = p2 = p3 = p4 = p4c = 0
p4_tested = 0
cand = {}
cof_min = {}
for n in bases:
    X = 6 * n
    for (q, eps, n2) in members:
        if q <= X + 2:
            continue
        a = v3(n2)
        K = max(9, a + 1)
        y = X % q
        hit = None
        for k in range(1, K + 1):
            y = T(y) % q
            if y == 1 or y == q - 1:
                hit = (k, 1 if y == 1 else -1)
                break
        chi = pow((36 * n * n - 4) % q, (q - 1) // 2, q)
        chi = 1 if chi == 1 else -1
        if hit:
            k, delta = hit
            edges.append((n, n2, k, eps, delta, a, n2 // 3 ** a, q))
            if not (n2 % 3 ** k == 0 and k <= a):
                p1 += 1
            if chi != eps:
                p2 += 1
            s = -eps * delta
            yk = X
            for _ in range(k):
                yk = T(yk) % q
            z = (6 * n2) % q
            for j in range(7):
                if (yk - s * z) % q:
                    p3 += 1
                    break
                yk, z = T(yk) % q, T(z) % q
        if a >= 1:
            p4_tested += 1
            yK = X % q
            for _ in range(a + 1):
                yK = T(yK) % q
            fixed = (yK * yK - 4) % q == 0
            if fixed != bool(hit):
                p4 += 1
            if chi == eps:
                cand[n] = cand.get(n, 0) + 1
                o = order_u(n, q, 6 * n2)
                g = 2 * 3 ** (a + 1)
                from math import gcd
                c = o // gcd(o, g)
                if (c == 1) != bool(hit):
                    p4c += 1
                if not hit:
                    cof_min[n] = min(cof_min.get(n, 10 ** 9), c)

say(f"edges: {len(edges)}")
say(f"P1 (3^k | n', k <= a) exceptions: {p1}")
say(f"P2 (character = eps) exceptions: {p2}")
say(f"P3 (orbit merge j = 0..6) exceptions: {p3}")
say(f"P4 (edge iff q | T^(a+1)(6n)^2 - 4) pairs tested: {p4_tested}, mismatches: {p4}")
say(f"P4b (edge iff cofactor c = 1, candidates with 3 | n' and character eps) mismatches: {p4c}")
top = sum(1 for e in edges if e[2] == e[5])
say(f"P6 share of edges at the top level k = a: {top}/{len(edges)} = {top / len(edges):.3f}")
byk = {}
for e in edges:
    byk[(e[5], e[2])] = byk.get((e[5], e[2]), 0) + 1
say(f"P6 edges by (a, k): {dict(sorted(byk.items()))}")
with_edge = sorted({e[0] for e in edges})
without = [n for n in bases if n not in with_edge]
say(f"P7 bases with an edge: {len(with_edge)} of {len(bases)}; without: {without}")
say(f"edges at a gear with r = 1 (n' a power of 3): {[e for e in edges if e[6] == 1]}")
say(f"edges with eps = delta: {sum(1 for e in edges if e[3] == e[4])}, eps = -delta: {sum(1 for e in edges if e[3] != e[4])}")
say("edges (n, n', k, eps, delta, a, r, q):")
for e in edges:
    say(f"  {e}")
say("tooth position (first 12 edges): residue chain 6n, T(6n), ..., T^k(6n) mod q, order of u = 3^(k+1) (delta = -1) or "
    "2 * 3^(k+1) (delta = 1)")
for e in edges[:12]:
    n, n2, k, eps, delta, a, r, q = e
    ch = [6 * n % q]
    for _ in range(k):
        ch.append(T(ch[-1]) % q)
    o = order_u(n, q, 6 * n2)
    say(f"  n={n} q={q} chain={ch} ord(u)={o} expected={3 ** (k + 1) * (2 if delta == 1 else 1)}")

say("P10 the bases without an edge: candidates (3 | n', character eps) and least cofactor c")
for n in without:
    say(f"  n={n}: candidates {cand.get(n, 0)}, least c {cof_min.get(n)}")

say("P8/P9 the tower map: m_k = T^k(6n)/6")
p9 = 0
twin_mk = {1: [], 2: [], 3: []}
for n in bases:
    Y = 6 * n
    for k in range(1, 5):
        Y = T(Y)
        m = Y // 6
        if v3(m) != k + v3(n):
            p9 += 1
        if k <= 3 and isprime(Y - 1) and isprime(Y + 1):
            twin_mk[k].append(n)
say(f"P9 v_3(m_k) = k + v_3(n), k = 1..4: exceptions {p9}")
for k in (1, 2, 3):
    say(f"P8 bases with m_{k} a twin base (both legs of level {k} prime): {len(twin_mk[k])} {twin_mk[k]}")

with open("session107_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
