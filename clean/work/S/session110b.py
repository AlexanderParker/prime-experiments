"""Session 110, B (P4): admissible kernel pairs with empty good classes for the shape r = 2.

A = alpha w^2, B = gamma v^2 (squarefree kernels). Good class k (mod the order of 3 modulo odd(alpha gamma)):
(alpha | Q) = -1 and (gamma | Q) = -eps at Q = 4 * 3^k + eps (session110.py checks this form against the reduced one).
Admissible: alpha != 1, alpha = 1 mod 3, gamma = 2 mod 3, the local conditions of alpha w^2 - gamma v^2 = 2 at the odd
primes of alpha gamma. Odd parts are built from primes dividing 3^L - 1, L <= LMAX. For every pair with no good class:
solve alpha w^2 - gamma v^2 = 2 (X = alpha w: X^2 - alpha gamma v^2 = 2 alpha) and list the bases n = (A - 1) / 3."""
import itertools
from sympy import factorint, jacobi_symbol, isprime
from sympy.ntheory import n_order
from sympy.solvers.diophantine.diophantine import diop_DN

LMAX = 36
DCAP = 10 ** 13
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


primes_by_L = {}
allp = set()
for L in range(1, LMAX + 1):
    ps = sorted(p for p in factorint(3 ** L - 1) if p != 2)
    primes_by_L[L] = ps
    allp |= set(ps)
order = {p: n_order(3, p) for p in allp}
say(f"odd primes dividing 3^L - 1, L <= {LMAX}: {len(allp)}")

empty = {}
tested = 0
for L in range(1, LMAX + 1):
    ps = primes_by_L[L]
    if len(ps) > 11:
        say(f"L={L}: {len(ps)} primes, skipped (over 11)")
        continue
    tab = {p: [[jacobi_symbol(p, 4 * 3 ** k + e) for e in (1, -1)] for k in range(L)] for p in ps}
    for assign in itertools.product((0, 1, 2), repeat=len(ps)):
        a_odd = [p for p, s in zip(ps, assign) if s == 1]
        g_odd = [p for p, s in zip(ps, assign) if s == 2]
        if a_odd and g_odd is not None:
            pass
        from math import lcm, prod
        per = 1
        for p in a_odd + g_odd:
            per = lcm(per, order[p])
        if per != L:
            continue  # counted at its own period
        ao, go = prod(a_odd), prod(g_odd)
        for sg, tg in itertools.product((0, 1), repeat=2):
            al, ga = 2 ** sg * ao, 2 ** tg * go
            if al == 1 or al % 3 != 1 or ga % 3 != 2:
                continue
            if any(jacobi_symbol(2 * al, p) != 1 for p in g_odd):
                continue
            if any(jacobi_symbol(-2 * ga, p) != 1 for p in a_odd):
                continue
            tested += 1
            ok = False
            for k in range(L):
                for ei, e in enumerate((1, -1)):
                    ja = (-1) ** sg
                    for p in a_odd:
                        ja *= tab[p][k][ei]
                    jg = (-1) ** tg
                    for p in g_odd:
                        jg *= tab[p][k][ei]
                    if ja == -1 and jg == -e:
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                empty[(al, ga)] = L
say(f"admissible kernel pairs tested: {tested}; with no good class: {len(empty)}")
say(f"empty pairs (alpha, gamma): period: {dict(sorted(empty.items(), key=lambda t: (t[0][0] * t[0][1], t[0])))}")

found = []
for (al, ga), L in sorted(empty.items(), key=lambda t: t[0][0] * t[0][1]):
    D = al * ga
    if D > DCAP:
        say(f"  ({al}, {ga}): D = {D} over cap, Pell not solved")
        continue
    sols = diop_DN(D, 2 * al)
    unit = diop_DN(D, 1)[0]
    ns = []
    for (x0, y0) in sols:
        for sx in (1, -1):
            x, y = sx * x0, y0
            for _ in range(40):
                X, Y = abs(x), abs(y)
                if X % al == 0 and Y > 0:
                    w = X // al
                    A = al * w * w
                    if A % 3 == 1 and A > 4:
                        ns.append((A - 1) // 3)
                x, y = x * unit[0] + D * y * unit[1], x * unit[1] + y * unit[0]
    ns = sorted(set(ns))
    say(f"  ({al}, {ga}) period {L}: fundamental {sols}; bases n: {len(ns)}; first {ns[:4]}")
    if ns:
        found.append((al, ga, ns))
say(f"pairs with a base: {len(found)}")
for al, ga, ns in found:
    tw = [n for n in ns if isprime(6 * n - 1) and isprime(6 * n + 1)]
    say(f"  ({al}, {ga}): smallest base n = {ns[0]}; twin bases among {len(ns)} listed: {tw[:3]}")
with open("session110b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
