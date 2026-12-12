"""Session 132: the laws that act on every gear at once. Depth and side on legs; side-cleared gears; least-gear test.

T(x) = x^3 - 3x. Side law (gate_character): a gear q not dividing X^2 - 4 divides a leg of the tower of X only if
(X^2 - 4 is a square mod q) iff (q = 1 mod 3).
"""
import sys

from sympy import factorint, isprime, legendre_symbol, primerange

out = open(sys.argv[1], "w", encoding="utf-8")


def pr(*a):
    print(*a, file=out)


def T(x):
    return x ** 3 - 3 * x


def sq(a, q):
    a %= q
    return a == 0 or legendre_symbol(a, q) == 1


pr("# Q1: bases 1..6, levels 1, 2: prime factors of both legs; class mod 3^(k+1); 36n^2-4 square mod q; q mod 3")
bad = 0
for n in range(1, 7):
    X = 6 * n
    for k in (1, 2):
        v = X
        for _ in range(k):
            v = T(v)
        for s, leg in (("-1", v - 1), ("+1", v + 1)):
            f = factorint(leg)
            cells = []
            for q in sorted(f):
                c = q % 3 ** (k + 1)
                cls = "+1" if c == 1 else ("-1" if c == 3 ** (k + 1) - 1 else f"{c}")
                s4 = sq(X * X - 4, q)
                ok = cls in ("+1", "-1") and s4 == (q % 3 == 1) and (9 * n * n - 1) % q != 0
                bad += not ok
                exp = f"^{f[q]}" if f[q] > 1 else ""
                cells.append(f"{q}{exp} [mod 3^{k + 1}: {cls}; sq: {s4}; q mod 3: {q % 3}; ok: {ok}]")
            pr(f"n={n} k={k} leg {s} = {leg} = " + " * ".join(cells))
pr(f"# Q1 exceptions: {bad}")

pr("# Q2: gears 5 <= q < 200 cleared by the side law from the tower of 6n (q | 9n^2-1, or character mismatch)")
gears = list(primerange(5, 200))
pr(f"# gears below 200: {len(gears)}")
for n in range(1, 7):
    X = 6 * n
    cl = [q for q in gears if (9 * n * n - 1) % q == 0 or (sq(X * X - 4, q) != (q % 3 == 1))]
    chk = all(((9 * n * n - 1) % q == 0) or legendre_symbol((-3 * (9 * n * n - 1)) % q, q) == -1 for q in cl)
    nl = [q for q in gears if q not in cl]
    pr(f"n={n} | cleared {len(cl)}: {cl} | Legendre form agrees: {chk} | least gear not cleared: {nl[0] if nl else '-'}")

pr("# Q3: centers M = 18w, w = 1..15: least gear, q^2 > M + 1?, both members prime?")
for w in range(1, 16):
    M = 18 * w
    q = min(min(factorint(M - 1)), min(factorint(M + 1)))
    pr(f"w={w} M={M} | M-1 = {factorint(M - 1)} | M+1 = {factorint(M + 1)} | least gear {q} | q^2 > M+1: {q * q > M + 1} | twin: {isprime(M - 1) and isprime(M + 1)}")

pr("# Q4: centers M <= 10^6 divisible by every gear q with q^2 <= M + 1")
ps = list(primerange(5, 1001))
hits = []
for M in range(6, 10 ** 6 + 1, 6):
    ok = True
    for q in ps:
        if q * q > M + 1:
            break
        if M % q:
            ok = False
            break
    if ok:
        hits.append(M)
pr(f"# Q4 centers: {hits}")
out.close()
