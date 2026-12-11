"""Session 108, C: the teeth of a base along the families of gears n' = c * 3^a (pairs 2c * 3^b -+ 1, c = 2 and 1).

Condition of the pair at b for the base n (K69 two_gear for c = 2, the half alone for c = 1), read with Jacobi
symbols for every b:
  c = 2: C+(n, b): (R | q+) = 1 and (L | q+) = 1;  C-(n, b): (R | q-) = 1 and (L | q-) = -1;
  c = 1: C+(n, b): (L R | q+) = 1;                  C-(n, b): (L R | q-) = -1;
  q-+ = 2c * 3^b -+ 1, R = 6n + 2, L = 6n - 2.
Reduced form (Jacobi reciprocity): for odd m, (m | q) = (q mod m | m) * (-1)^((m-1)/2 * (q-1)/2), and (2 | q) by q mod 8;
q mod m depends on 3^b mod m only. So the condition depends on b through 3^b mod m+ and m- (odd parts of 3n -+ 1),
with period P(n) = lcm(ord_{m+}(3), ord_{m-}(3)).
Checks: P8 reduced form = direct Jacobi for b = 2..120 at all 55 bases, and the direct pattern periodic for b in
2..2P+1 where P(n) <= 60; P9 G(n) (from the reduced form over one period) nonempty, density; P10 bases 103, 170, 172."""
from math import lcm
from sympy import isprime, jacobi_symbol
from sympy.ntheory import n_order

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def split2(m):
    e = 0
    while m % 2 == 0:
        m //= 2
        e += 1
    return e, m


def jac_reduced(x, b, c, sgn):
    """(x | q) for q = 2c * 3^b + sgn, x > 0, from q mod 8 and q mod (odd part of x)."""
    e, m = split2(x)
    q8 = (2 * c * pow(3, b, 8) + sgn) % 8
    j2 = 1 if q8 in (1, 7) else -1
    val = j2 ** e
    if m > 1:
        qm = (2 * c * pow(3, b, m) + sgn) % m
        s = -1 if (m % 4 == 3 and q8 % 4 == 3) else 1
        val *= s * jacobi_symbol(qm, m)
    return val


def cond_direct(n, b, c):
    R, L = 6 * n + 2, 6 * n - 2
    qp, qm = 2 * c * 3 ** b + 1, 2 * c * 3 ** b - 1
    if c == 2:
        return (jacobi_symbol(R, qp) == 1 and jacobi_symbol(L, qp) == 1,
                jacobi_symbol(R, qm) == 1 and jacobi_symbol(L, qm) == -1)
    return jacobi_symbol(L * R, qp) == 1, jacobi_symbol(L * R, qm) == -1


def cond_reduced(n, b, c):
    R, L = 6 * n + 2, 6 * n - 2
    rp, lp = jac_reduced(R, b, c, 1), jac_reduced(L, b, c, 1)
    rm, lm = jac_reduced(R, b, c, -1), jac_reduced(L, b, c, -1)
    if c == 2:
        return (rp == 1 and lp == 1, rm == 1 and lm == -1)
    return rp * lp == 1, rm * lm == -1


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
for c in (2, 1):
    red_mis = 0
    per_tested = per_exc = 0
    nonempty = 0
    dens = []
    rows = []
    for n in bases:
        _, mp = split2(3 * n + 1)
        _, mm = split2(3 * n - 1)
        P = lcm(n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
        for b in range(2, 121):
            if cond_direct(n, b, c) != cond_reduced(n, b, c):
                red_mis += 1
        if P <= 60:
            per_tested += 1
            pat = [cond_direct(n, b, c) for b in range(2, 2 * P + 2)]
            if any(pat[i] != pat[i + P] for i in range(P)):
                per_exc += 1
        G = sorted({b % P for b in range(2, P + 2) if any(cond_reduced(n, b, c))})
        nonempty += bool(G)
        dens.append(len(G) / P)
        rows.append((n, P, len(G)))
    say(f"c = {c}: reduced form vs direct Jacobi, b = 2..120, 55 bases: mismatches {red_mis}")
    say(f"  direct periodicity where P(n) <= 60: tested {per_tested}, exceptions {per_exc}")
    say(f"  G(n) nonempty at {nonempty} of {len(bases)}; density mean {sum(dens) / len(dens):.3f}, "
        f"min {min(dens):.3f}, max {max(dens):.3f}")
    say(f"  (n, P(n), |G(n)|): {rows}")
    for n in (103, 170, 172):
        _, mp = split2(3 * n + 1)
        _, mm = split2(3 * n - 1)
        P = lcm(n_order(3, mp) if mp > 1 else 1, n_order(3, mm) if mm > 1 else 1)
        G = [b for b in range(2, P + 2) if any(cond_reduced(n, b, c))]
        say(f"  n={n}: P={P}, |G|={len(G)}, least b >= 2 in G: {G[:8]}")
    if c == 2:
        say(f"  bases with b = 15 in G(n): {[n for n in bases if any(cond_reduced(n, 15, c))]}")
with open("session108c_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
