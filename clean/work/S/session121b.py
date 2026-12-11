"""Session 121b: the departure of session121 (slot factors that are rows of n: 120 observed, 62.9 expected).
(1) Decompose every slot factor d that is a row of n by where d sits relative to the row q:
    same level opposite leg / same level same leg / other level; and whether q's leg is q* itself (cofactor c = 1,
    cofactor column t = 0).
(2) The opposite-leg law, checked on every pair: for q a row of one leg of level k with signed cofactor c
    (leg = q* c, signed legs 1 - Y and Y + 1) and d a row of the other leg of level k:
    d | 2 - q*  iff  d | c - 1  (iff d | t, c = 1 - 6t).
(3) The baseline rerun with the t = 0 rows (prime legs) removed, and with the opposite-leg rows removed.
(4) Group depth e of the slot factors that are not rows, not pins, and not from prime slots."""
from math import sqrt
from flint import fmpz
from sympy import isprime

out = []


def say(s=""):
    out.append(s)
    print(s, flush=True)


def fac(m):
    m = abs(int(m))
    if m < 2:
        return {}
    return {int(p): int(e) for p, e in fmpz(m).factor()}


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


def T(x):
    return x ** 3 - 3 * x


def order_data(X, d):
    disc = (X * X - 4) % d
    if disc == 0:
        return 'P', None, None, (1 if X % d == 2 else 2)
    if pow(disc, (d - 1) // 2, d) == 1:
        grp, N = 'F', d - 1
    else:
        grp, N = 'T', d + 1
    fN = fac(N)
    o = N
    for p in fN:
        while o % p == 0 and lucV(X, o // p, d) == 2:
            o //= p
    return grp, N, fN, o


def rowlevel(o):
    a = v3(o)
    if a >= 1 and (o == 3 ** a or o == 2 * 3 ** a):
        return a - 1
    return None


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
pairs_checked = pairs_exc = 0
law_hits = 0
decomp = {}
rows_t0 = 0
recs = []
for n in bases:
    X = 6 * n
    AB = 9 * n * n - 1
    Ys = {1: T(X)}
    Ys[2] = T(Ys[1])
    legs = {}
    for k in (1, 2):
        legs[(k, '-')] = 1 - Ys[k]
        legs[(k, '+')] = Ys[k] + 1
    rowsof = {key: [p for p in fac(L) if p >= 5] for key, L in legs.items()}
    for (k, sg), qs in rowsof.items():
        L = legs[(k, sg)]
        other = rowsof[(k, '+' if sg == '-' else '-')]
        for q in qs:
            qs_ = q if q % 6 == 1 else -q
            c = L // qs_
            assert qs_ * c == L
            t0 = (c == 1)
            rows_t0 += t0
            s = 2 - qs_
            # (2) the law on every opposite-leg row d
            for d in other:
                pairs_checked += 1
                lhs = s % d == 0
                rhs = (c - 1) % d == 0
                pairs_exc += lhs != rhs
                law_hits += lhs
            for d in fac(s):
                grp, N, fN, o = order_data(X, d)
                lv = rowlevel(o) if grp != 'P' else None
                if AB % d == 0:
                    where = 'pin'
                elif lv is None:
                    where = 'not a row'
                elif lv == k and d in other:
                    where = 'same level, opposite leg'
                elif lv == k:
                    where = 'same level, same leg'
                else:
                    where = f'row at level {lv} (q at level {k})'
                key = (where, 't=0' if t0 else 't!=0')
                decomp[key] = decomp.get(key, 0) + 1
                recs.append(dict(n=n, k=k, q=q, s=s, d=d, grp=grp, N=N, fN=fN, o=o, e=(v3(N) if N else None),
                                 where=where, t0=t0, sprime=(len(fac(s)) == 1 and abs(s) == d)))

say(f"twin bases {len(bases)}; rows with cofactor c = 1 (the leg is the row): {rows_t0}")
say("")
say(f"OPPOSITE-LEG LAW: pairs (row q, row d of the other leg, same level) checked {pairs_checked}, "
    f"exceptions {pairs_exc}; pairs with d | slot(q): {law_hits}")
say("")
say("DECOMPOSITION of slot factors by position of d (and whether q's cofactor column t is 0):")
for key in sorted(decomp):
    say(f"  {key[0]:40s} {key[1]:5s} {decomp[key]}")


def phi_from(fd):
    r = 1
    for p, e in fd.items():
        r *= (p - 1) * p ** (e - 1)
    return r


def rows_test(sel, label):
    sel = [r for r in sel if r['grp'] != 'P']
    obs = sum(r['where'] not in ('not a row', 'pin') for r in sel)
    ex = sum(2 * (3 ** r['e'] - 1) / r['N'] for r in sel)
    var = sum((2 * (3 ** r['e'] - 1) / r['N']) * (1 - 2 * (3 ** r['e'] - 1) / r['N']) for r in sel)
    say(f"  {label}: factors {len(sel)}, rows of n obs {obs} exp {ex:.2f} z {(obs - ex) / sqrt(var):+.2f}")


say("")
say("ROW EXCESS after removing the mechanism (non-prime-slot factors and all factors):")
rows_test([r for r in recs if not r['sprime']], "non-prime-slot, all")
rows_test([r for r in recs if not r['sprime'] and not r['t0']], "non-prime-slot, t != 0")
rows_test([r for r in recs if not r['sprime'] and r['where'] != 'same level, opposite leg'],
          "non-prime-slot, opposite-leg rows removed")
rows_test([r for r in recs if not r['t0']], "all factors, t != 0")
rows_test([r for r in recs if not r['t0'] and r['where'] != 'same level, opposite leg'],
          "all factors, t != 0, opposite-leg rows removed")
say("")
pe = [0.5, 1 / 3, 1 / 9, 1 / 18]
for lab, sel in [("non-row, non-pin, non-prime-slot factors", [r for r in recs if r['where'] == 'not a row' and
                                                               not r['sprime']]),
                 ("  level 1", [r for r in recs if r['where'] == 'not a row' and not r['sprime'] and r['k'] == 1]),
                 ("  level 2", [r for r in recs if r['where'] == 'not a row' and not r['sprime'] and r['k'] == 2])]:
    obs = [0, 0, 0, 0]
    for r in sel:
        obs[min(r['e'], 3)] += 1
    nT = len(sel)
    say(f"GROUP DEPTH e, {lab}: {nT}; " + "  ".join(
        f"[{nm}] obs {obs[b]} exp {pe[b] * nT:.1f} z {(obs[b] - pe[b] * nT) / sqrt(nT * pe[b] * (1 - pe[b])):+.2f}"
        for b, nm in enumerate(['0', '1', '2', '>=3'])))
say("")
say("SMALL d among non-row non-pin slot factors (d <= 200): count, and the d mod 3 split")
sm = {}
for r in recs:
    if r['where'] == 'not a row' and r['d'] <= 200:
        sm[r['d']] = sm.get(r['d'], 0) + 1
say("  " + ", ".join(f"{d}:{c}" for d, c in sorted(sm.items())))
with open("session121b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
