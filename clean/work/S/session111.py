"""Session 111, A: the forward half as classes of n' mod 2AB (P2), the self and mirror classes (P3), the independence of
the forward and reverse halves (P4), the S107 edges against the classes (P5).

Forward half at q' = 6n' + eps' for the base n: (AB | q') = eps', AB = 9n^2 - 1 (Legendre symbol, q' prime above 6n + 2).
Reverse half at q = 6n + eps for the base n': (A'B' | q) = eps, A'B' = 9n'^2 - 1.
Edge (S107): the orbit of 6n under T(x) = x^3 - 3x mod q' reaches +-1 at a level 1..a, a = v_3(n') >= 1."""
from sympy import jacobi_symbol

LIM = 10 ** 6
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


sieve = bytearray([1]) * (LIM + 3)
sieve[0] = sieve[1] = 0
for i in range(2, int((LIM + 2) ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))


def isp(m):
    return m < len(sieve) and sieve[m] == 1


bases = [n for n in range(1, 301) if isp(6 * n - 1) and isp(6 * n + 1)]
twin = [n for n in range(1, LIM // 6) if isp(6 * n - 1) and isp(6 * n + 1)]

# P2, P3
exc = 0
cells = 0
self_tot = self_fail = mir_tot = mir_succ = 0
for n in bases:
    AB = 9 * n * n - 1
    M = 2 * AB
    seen = {}
    for n2 in range(n + 1, LIM // 6 + 1):
        for e in (1, -1):
            q = 6 * n2 + e
            if q > LIM or not isp(q) or q <= 6 * n + 2:
                continue
            h = jacobi_symbol(AB, q) == e
            key = (n2 % M, e)
            if key in seen:
                if seen[key] != h:
                    exc += 1
            else:
                seen[key] = h
            if n2 % M == n % M:
                self_tot += 1
                self_fail += not h
            if (n2 + n) % M == 0:
                mir_tot += 1
                mir_succ += h
    cells += len(seen)
say(f"P2: bases {len(bases)}; (class of n' mod 2AB, eps') cells with a prime gear: {cells}; exceptions to constancy: {exc}")
say(f"P3: self class n' = n mod 2AB: gears {self_tot}, half fails at {self_fail}; mirror class n' = -n mod 2AB: gears "
    f"{mir_tot}, half holds at {mir_succ}")

# P4: forward half (n -> q') against reverse half (n' -> q), twin pairs n < n', n <= 300, n' <= 20000
tab = {}
for n in bases:
    AB = 9 * n * n - 1
    for n2 in twin:
        if n2 <= n:
            continue
        if n2 > 20000:
            break
        A2B2 = 9 * n2 * n2 - 1
        for e2 in (1, -1):
            f = jacobi_symbol(AB, 6 * n2 + e2) == e2
            for e in (1, -1):
                r = jacobi_symbol(A2B2, 6 * n + e) == e
                tab[(f, r)] = tab.get((f, r), 0) + 1
tot = sum(tab.values())
pf = (tab.get((True, True), 0) + tab.get((True, False), 0)) / tot
pr = (tab.get((True, True), 0) + tab.get((False, True), 0)) / tot
dev = max(abs(tab.get((f, r), 0) / tot - (pf if f else 1 - pf) * (pr if r else 1 - pr)) for f in (True, False)
          for r in (True, False))
say(f"P4: (forward half, reverse half) table over {tot} (n, n', eps', eps): {dict(sorted(tab.items()))}; "
    f"margins forward {pf:.4f}, reverse {pr:.4f}; largest |joint - product| {dev:.4f}")


# P5: the S107 edges
def v3(m):
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v


edges = []
for n in bases:
    X = 6 * n
    AB = 9 * n * n - 1
    for n2 in twin:
        for e in (1, -1):
            q = 6 * n2 + e
            if q > LIM or q <= X + 2:
                continue
            a = v3(n2)
            if a == 0:
                continue
            yv = X % q
            for _ in range(a):
                yv = (yv * yv * yv - 3 * yv) % q
                if yv == 1 or yv == q - 1:
                    edges.append((n, n2, e))
                    break
eb = sorted({n for n, _, _ in edges})
ins = [(n, n2, e) for n, n2, e in edges if (n2 - n) % (2 * (9 * n * n - 1)) == 0]
inm = [(n, n2, e) for n, n2, e in edges if (n2 + n) % (2 * (9 * n * n - 1)) == 0]
say(f"P5: S107 edges recovered: {len(edges)} at {len(eb)} bases; in the self class: {len(ins)} {ins}; in the mirror "
    f"class: {len(inm)} {inm}")
rs = {}
for n, n2, e in edges:
    r = n2 // 3 ** v3(n2)
    k = 'r = 1' if r == 1 else ('r = 2' if r == 2 else ('r = 2^j, j >= 2' if r & (r - 1) == 0 else
                                                       'r with an odd prime l >= 5'))
    rs[k] = rs.get(k, 0) + 1
say(f"P5: edges by shape of r': {dict(sorted(rs.items()))}")
say(f"P5: all edges: {edges}")
with open("session111_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
