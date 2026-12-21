"""Session 168: the producer tested against the band.

Sections:
  1. gate of the manager's frame (towers, level-1 and level-2 columns, the S-tower column 2907, WCV at F^3);
  2. the size laws checked: closed forms of both towers, least columns, rho at d = 1..5;
  3. table (e): every column with rho_d < 3 at d = 1..5 of the towers (depth at d) and of the 7-line (depth at 1);
  4. the counterpoint: the three named rulings of A_1 (T, S, 7-line; depth supplied at level 1) read at the
     column's own level L = v_3(y), L = 1..5, every column of own level L below F_L^3, factored, with depth at L;
  5. the goal-test estimate for the own-level reading (HEURISTIC, 12 C_2 / (ln M)^2 per column).
Run: uv run --no-project --with sympy --with mpmath python session168a.py
Every factorization is complete (members below 10^10; sympy factorint).
"""
import math
from pathlib import Path

import mpmath as mp
from sympy import factorint, isprime

OUT = Path(__file__).with_name('session168a_out.txt')
LINES = []


def say(s=''):
    LINES.append(s)
    print(s)


def T(x):
    return x ** 3 - 3 * x


def S(x):
    return 3 * x ** 3 - 3 * x


def SEV(m):
    return 3 * m * (m * m - 7)


def F(d):
    return 6 * 3 ** d - 1


def it(f, x, d):
    for _ in range(d):
        x = f(x)
    return x


def lnint(n):
    n = abs(n)
    if n.bit_length() < 900:
        return math.log(n)
    s = n.bit_length() - 64
    return math.log(n >> s) + s * math.log(2)


def fac(n):
    n = abs(n)
    if n == 1:
        return '1'
    f = factorint(n)
    return ' * '.join(('%d^%d' % (p, e)) if e > 1 else str(p) for p, e in sorted(f.items()))


def deep(n, d):
    """every prime factor q of n has q >= 5 and q = +-1 mod 2 * 3^(d+1) (K89 `deep`)."""
    M = 2 * 3 ** (d + 1)
    for p in factorint(abs(n)):
        if p < 5 or p % M not in (1, M - 1):
            return False
    return True


def v3(n):
    n = abs(n)
    k = 0
    while n % 3 == 0:
        n //= 3
        k += 1
    return k


def teeth(c, v):
    """for 6y = c with 3^v | y: is w = y/3^v on a p+ tooth / a p- tooth (K110 toothP / toothM), by the factors."""
    N = 6 * 3 ** v
    w = c // N
    on_p = on_m = False
    for a in range(1, int(math.isqrt(c + 1) // N) + 2):
        for e in (1, -1):
            A = a * N + e
            if A > 1 and (c + 1) % A == 0:
                B = (c + 1) // A
                if (B - e) % N == 0 and (B - e) // N >= 1 and A < c + 1:
                    on_p = True
        A = a * N + 1
        if (c - 1) % A == 0:
            B = (c - 1) // A
            if (B + 1) % N == 0 and (B + 1) // N >= 1:
                on_m = True
        A = a * N - 1
        if A > 1 and (c - 1) % A == 0:
            B = (c - 1) // A
            if (B - 1) % N == 0 and (B - 1) // N >= 1:
                on_m = True
    return w, on_p, on_m


def row(c, d, L=None):
    lo, hi = c - 1, c + 1
    tw = isprime(lo) and isprime(hi)
    s = '6y = %d, y = %d, members %s | %s; deep at %d: %s, %s; twin: %s' % (
        c, c // 6, fac(lo), fac(hi), d, deep(lo, d), deep(hi, d), 'yes' if tw else 'no')
    if L is not None:
        s += '; own level %d, deep at %d: %s, %s' % (L, L, deep(lo, L), deep(hi, L))
    return s, tw


# ---------------------------------------------------------------- 1. gate
def gate():
    say('== 1. gate of the manager\'s frame')
    for X in (3, 6):
        r = [lnint(it(T, X, d)) / math.log(F(d)) for d in range(1, 6)]
        say('T-tower from X = %d: rho at d = 1..5: %s' % (X, ', '.join('%.2f' % x for x in r)))
    r = [lnint(it(S, 2, d)) / math.log(F(d)) for d in range(1, 6)]
    say('S-tower from m = 2: rho at d = 1..5: %s' % ', '.join('%.2f' % x for x in r))
    say('T(3) = %d, T^2(3) = %d, T(6) = %d, T^2(6) = %d; S(2) = %d, S^2(2) = %d' % (
        T(3), T(T(3)), T(6), T(T(6)), S(2), S(S(2))))
    say('level 1, columns T(X) below F_1^3 = %d:' % F(1) ** 3)
    for X in (3, 6, 9, 12, 15):
        s, _ = row(T(X), 1)
        say('  X = %d: %s' % (X, s))
    say('  X = 18: T(18) + 1 = %d >= F_1^3: %s' % (T(18) + 1, T(18) + 1 >= F(1) ** 3))
    say('level 2, F_2^3 = %d:' % F(2) ** 3)
    s, _ = row(T(T(3)), 2)
    say('  T^2(3): %s' % s)
    c = T(T(6))
    say('  T^2(6) = %d: members %s | %s (above the band: %s)' % (c, fac(c - 1), fac(c + 1), c + 1 > F(2) ** 3))
    c = S(S(2))
    s, _ = row(c, 2)
    w, op, om = teeth(c, 2)
    say('  S^2(2): %s; w = %d, on p+ tooth %s, on p- tooth %s (107 = 2*54 - 1, 163 = 3*54 + 1: w = 6*54 + (2 - 3))'
        % (s, w, op, om))
    # WCV at F_v^3
    mp.mp.dps = 30

    def m_ss(s):
        return mp.power(2, 1 - 2 * s) * (mp.beta(1 - s, 1 - s) + 2 * mp.beta(1 - s, 2 * s - 1))

    say('WCV with the size X_v = F_v^3: ln(bound/covol) = min over s in (1/2, 1) of')
    say('  3^v ln m(s, s) + 2 s ln X_v - ((3^v (2v + 1) - 1)/4) ln 3')
    vals = []
    for v in range(1, 9):
        n = 3 ** v
        lnX = 3 * mp.log(F(v))
        lncov = mp.mpf(n * (2 * v + 1) - 1) / 4 * mp.log(3)

        def f(s):
            return n * mp.log(m_ss(s)) + 2 * s * lnX - lncov
        a, b = mp.mpf('0.5') + mp.mpf('1e-12'), mp.mpf(1) - mp.mpf('1e-12')
        g = (mp.sqrt(5) - 1) / 2
        for _ in range(160):
            c1, c2 = b - g * (b - a), a + g * (b - a)
            if f(c1) < f(c2):
                b = c2
            else:
                a = c1
        s0 = (a + b) / 2
        vals.append(float(f(s0)))
        say('  v = %d: s = %.5f, ln(bound/covol) = %.2f' % (v, float(s0), float(f(s0))))
    say('  list: ' + ', '.join('%.2f' % x for x in vals))
    say()


# ---------------------------------------------------------------- 2. size laws
def lucas(n):
    a, b = 2, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def sizes():
    say('== 2. size laws: closed forms and least columns')
    say('T^d(3) = L_(2 * 3^d) (Lucas): ' + ', '.join(str(it(T, 3, d) == lucas(2 * 3 ** d)) for d in range(1, 6)))
    lam3 = (3 + math.sqrt(5)) / 2
    mu2 = (math.sqrt(3) * 2 + math.sqrt(3 * 4 - 4)) / 2
    say('ln lambda_3 = %.6f (lambda_3 = phi^2), ln mu_2 = %.6f (mu_2 = sqrt3 + sqrt2)' % (math.log(lam3), math.log(mu2)))
    say(' d | ln F_d | ln T^d(3) | 3^d ln lambda_3 | rho_d(T, 3) | ln S^d(2) | 3^d ln mu_2 - ln sqrt3 | rho_d(S, 2)')
    for d in range(1, 6):
        lt, ls = lnint(it(T, 3, d)), lnint(it(S, 2, d))
        say('%2d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f' % (
            d, math.log(F(d)), lt, 3 ** d * math.log(lam3), lt / math.log(F(d)), ls,
            3 ** d * math.log(mu2) - 0.5 * math.log(3), ls / math.log(F(d))))
    say('monotone in the parameter (least column at X = 3, m = 2): T^d(X) < T^d(X + 3) for X in 3..60, d = 1..3: %s; '
        'S^d(m) < S^d(m + 1) for m in 2..60, d = 1..3: %s' % (
            all(it(T, X, d) < it(T, X + 3, d) for X in range(3, 61, 3) for d in range(1, 4)),
            all(it(S, m, d) < it(S, m + 1, d) for m in range(2, 61) for d in range(1, 4))))
    say('band analog of window_tower, by the iff of section 5 (checked on X <= 300, m <= 300, d = 1..5):')
    okT = all((it(T, X, d) + 1 < F(d) ** 3) == ((d == 1 and X <= 15) or (d == 2 and X == 3))
              for X in range(3, 301, 3) for d in range(1, 6))
    okS = all((it(S, m, d) + 1 < F(d) ** 3) == ((d == 1 and m <= 11) or (d == 2 and m == 2))
              for m in range(2, 301) for d in range(1, 6))
    say('  T: %s; S: %s' % (okT, okS))
    say()


# ---------------------------------------------------------------- 3. table (e)
def table_e():
    say('== 3. every column with rho_d < 3 at d = 1..5, depth supplied at d by construction')
    for name, f, start, step in (('T-tower (X in 3Z)', T, 3, 3), ('S-tower', S, 2, 1)):
        say('-- %s' % name)
        for d in range(1, 6):
            x = start
            n = 0
            while True:
                c = it(f, x, d)
                if c + 1 >= F(d) ** 3:
                    break
                s, _ = row(c, d)
                say('  d = %d, parameter %d: rho = %.3f; %s' % (d, x, math.log(c) / math.log(F(d)), s))
                n += 1
                x += step
            say('  d = %d: %d columns' % (d, n))
    say('-- 7-line 6y = 3m(m^2 - 7) (depth at d = 1 only), columns below F_1^3')
    seen = set()
    for m in range(1, 13):
        c = abs(SEV(m))
        if c + 1 >= F(1) ** 3:
            say('  m = %d: 6y = %d, above F_1^3' % (m, c))
            continue
        if c in seen:
            say('  m = %d: 6y = %d, same column as before' % (m, c))
            continue
        seen.add(c)
        s, _ = row(c, 1)
        say('  m = %d: rho_1 = %.3f; %s' % (m, math.log(c) / math.log(F(1)), s))
    say()


# ---------------------------------------------------------------- 4. own level
RULINGS = (('T', T), ('S', S), ('7-line', SEV))


def own_level():
    say('== 4. counterpoint: the named rulings of A_1 read at the column\'s own level L = v_3(y), L = 1..5')
    say('every parameter p >= 1 with 6 | c = |f(p)| > 0, v_3(c/6) = L exactly and c + 1 < F_L^3 (depth at 1 by')
    say('construction; depth at L read off the factors)')
    counts = {}
    est_rows = {}
    for name, f in RULINGS:
        for L in range(1, 6):
            B = F(L) ** 3
            cols = {}
            p = 1
            while True:
                c = abs(f(p))
                if p >= 4 and c + 1 >= B:
                    break
                if c > 0 and c % 6 == 0 and c + 1 < B and v3(c // 6) == L:
                    cols.setdefault(c, []).append(p)
                p += 1
            counts[(name, L)] = len(cols)
            est_rows[(name, L)] = sorted(cols)
            say('-- %s, L = %d: %d columns' % (name, L, len(cols)))
            for c in sorted(cols):
                s, tw = row(c, 1, L)
                say('  p = %s: rho_L = %.3f; %s' % (','.join(map(str, cols[c])), math.log(c) / math.log(F(L)), s))
    say('counts of own-level band columns (ruling: L = 1..5): ' + '; '.join(
        '%s: %s' % (n, ', '.join(str(counts[(n, L)]) for L in range(1, 6))) for n, _ in RULINGS))
    say('d >= 2 read at the own level: T^2(X), X in 3Z, X <= 300, own level L = v_3(T^2(X)/6), T^2(X) + 1 < F_L^3:')
    hits = [X for X in range(3, 301, 3) if it(T, X, 2) + 1 < F(v3(it(T, X, 2) // 6)) ** 3]
    say('  X = %s' % hits)
    hitsS = [m for m in range(2, 301) if it(S, m, 2) + 1 < F(v3(it(S, m, 2) // 6)) ** 3]
    say('  S^2(m), m <= 300, same reading: m = %s' % hitsS)
    say()
    return est_rows


# ---------------------------------------------------------------- 5. estimate
def estimate(est_rows):
    say('== 5. goal-test estimate for the own-level reading (HEURISTIC): a column with members c -+ 1, both')
    say('+-1 mod N_L, is all-deep at L with chance about 12 C_2 / (ln c)^2 = 7.92 / (ln c)^2 (prime members; the')
    say('two-factor all-deep members add a share below 3^-L ln ln c and are left out)')
    K = 12 * 0.6601618158
    tot = 0.0
    for L in range(1, 6):
        e = sum(K / math.log(c) ** 2 for n, _ in RULINGS for c in est_rows[(n, L)])
        tot += e
        say('  L = %d: columns %d, expected all-deep at L: %.3f' % (
            L, sum(len(est_rows[(n, L)]) for n, _ in RULINGS), e))
    # tail: scale the L = 5 columns by 27^(L-5) (the own-level parameters scale by 3 per level)
    base = [c for n, _ in RULINGS for c in est_rows[(n, 5)]]
    tail = 0.0
    for L in range(6, 20001):
        sh = (L - 5) * math.log(27)
        tail += sum(K / (math.log(c) + sh) ** 2 for c in base)
    say('  levels 6..20000 (L = 5 columns scaled by 27 per level): expected %.3f; the sum converges (terms ~ 1/L^2)'
        % tail)
    say('  tail beyond 20000 below %.4f' % (len(base) * K / (math.log(27) ** 2 * 20000)))
    say()


def main():
    gate()
    sizes()
    table_e()
    est = own_level()
    estimate(est)
    OUT.write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
