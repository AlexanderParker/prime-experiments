"""Session 110, E: the union of the congruence shapes r = 1 and r = 2 over the admissible kernel pairs.

Same admissible pairs as session110b.py (alpha = kernel of A, gamma = kernel of B; alpha != 1 here also includes
alpha = 1, the square bases). r = 2 good class: (alpha | Q) = -1, (gamma | Q) = -eps at Q = 4 * 3^k + eps, k mod L.
r = 1 good class: (alpha gamma | Q) = eps at Q = 2 * 3^k + eps, k mod lcm(L, 2) (the half alone). Report the pairs
empty in r = 2, empty in r = 1, empty in both; for pairs empty in both, solve alpha w^2 - gamma v^2 = 2."""
import itertools
from math import lcm, prod
from sympy import factorint, jacobi_symbol
from sympy.ntheory import n_order
from sympy.solvers.diophantine.diophantine import diop_DN

LMAX = 36
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


primes_by_L = {L: sorted(p for p in factorint(3 ** L - 1) if p != 2) for L in range(1, LMAX + 1)}
order = {p: n_order(3, p) for L in primes_by_L for p in primes_by_L[L]}
tested = 0
e2, e1, both = [], [], []
sq_tested = 0
sq_e1 = []
for L in range(1, LMAX + 1):
    ps = primes_by_L[L]
    if len(ps) > 11:
        say(f"L={L}: {len(ps)} primes, skipped")
        continue
    L2 = lcm(L, 2)
    for assign in itertools.product((0, 1, 2), repeat=len(ps)):
        a_odd = [p for p, s in zip(ps, assign) if s == 1]
        g_odd = [p for p, s in zip(ps, assign) if s == 2]
        per = 1
        for p in a_odd + g_odd:
            per = lcm(per, order[p])
        if per != L:
            continue
        ao, go = prod(a_odd), prod(g_odd)
        for sg, tg in itertools.product((0, 1), repeat=2):
            al, ga = 2 ** sg * ao, 2 ** tg * go
            if al % 3 != 1 or ga % 3 != 2:
                continue
            if any(jacobi_symbol(2 * al, p) != 1 for p in g_odd):
                continue
            if any(jacobi_symbol(-2 * ga, p) != 1 for p in a_odd):
                continue
            g1 = any(jacobi_symbol(al * ga, 2 * 3 ** k + e) == e for k in range(L2) for e in (1, -1))
            if al == 1:
                sq_tested += 1
                if not g1:
                    sq_e1.append(ga)
                continue
            tested += 1
            g2 = any(jacobi_symbol(al, 4 * 3 ** k + e) == -1 and jacobi_symbol(ga, 4 * 3 ** k + e) == -e
                     for k in range(L) for e in (1, -1))
            if not g2:
                e2.append((al, ga))
            if not g1:
                e1.append((al, ga))
            if not g1 and not g2:
                both.append((al, ga))
say(f"admissible pairs alpha != 1: {tested}; r = 2 empty: {len(e2)} {e2}; r = 1 empty: {len(e1)} {e1}; both empty: "
    f"{len(both)} {both}")
say(f"square kernels (alpha = 1): {sq_tested}; r = 1 empty: {len(sq_e1)} {sq_e1}")
for al, ga in both + [(1, g) for g in sq_e1]:
    D = al * ga
    try:
        sols = diop_DN(D, 2 * al)
    except Exception as ex:
        sols = f"error {ex}"
    say(f"  ({al}, {ga}): fundamental solutions of X^2 - {D} Y^2 = {2 * al}: {sols}")
with open("session110e_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
