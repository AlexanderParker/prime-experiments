"""Session 116: the split of the level-1 and level-2 legs of the 55 twin bases n <= 300 (legs and mirror slots fully
factored with sympy factorint, no limit).

Column x <-> signed value 1 - 6x; cplus(a, b) = a + b - 6ab. Minus leg column m (signed 1 - 6m = 1 - Y), plus leg
column -m (signed Y + 1). Row x with cofactor column t: cplus(x, t) = leg column. Mirror slot 1 + 6x.
Checks: exchange law t2 = cplus(x1, s) when t1 = cplus(x2, s); two-leg sum; cross law (d | mirror(x) and d | mirror(x')
iff d | 12(t + t') - 2, d coprime to the cofactor of x'); classification of the prime factors of mirror slots."""
from sympy import isprime, factorint

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def cplus(a, b):
    return a + b - 6 * a * b


def rows(Y):
    res = {}
    for side, leg, Ls in (('-', Y - 1, 1 - Y), ('+', Y + 1, Y + 1)):
        lst = []
        for q in sorted(factorint(leg)):
            ps = q if q % 6 == 1 else -q
            c = Ls // ps
            lst.append(dict(q=q, ps=ps, x=(1 - ps) // 6, c=c, t=(1 - c) // 6, mir=2 - ps,
                            mf=[d for d in factorint(abs(2 - ps)) if d >= 5] if abs(2 - ps) > 1 else []))
        res[side] = lst
    return res


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
ex_exc = ex_checks = sum_exc = cross_exc = cross_checks = cross_hits = 0
cls = {}
pairs = 0
for n in bases:
    X = 6 * n
    A, B = 3 * n + 1, 3 * n - 1
    earlier_legs = [X - 1, X + 1]
    earlier_mirrors = []
    Y = X
    for k in (1, 2):
        Y = T(Y)
        m = Y // 6
        R = rows(Y)
        for side, col in (('-', m), ('+', -m)):
            for r in R[side]:
                if cplus(r['x'], r['t']) != col:
                    ex_exc += 1
            for r1 in R[side]:
                for r2 in R[side]:
                    if r1['q'] == r2['q']:
                        continue
                    ex_checks += 1
                    s = (1 - r1['c'] // r2['ps']) // 6
                    if r1['c'] % r2['ps'] or cplus(r2['x'], s) != r1['t'] or cplus(r1['x'], s) != r2['t']:
                        ex_exc += 1
        for a in R['-']:
            for b in R['+']:
                if a['ps'] * a['c'] + b['ps'] * b['c'] != 2:
                    sum_exc += 1
        for side, other in (('-', '+'), ('+', '-')):
            for r in R[side]:
                for d in r['mf']:
                    for r2 in R[other]:
                        if r2['c'] % d == 0:
                            continue
                        cross_checks += 1
                        act = r2['mir'] % d == 0
                        cross_hits += act
                        if act != ((12 * (r['t'] + r2['t']) - 2) % d == 0):
                            cross_exc += 1
        for side, other in (('-', '+'), ('+', '-')):
            for r in R[side]:
                if isprime(abs(r['mir'])):
                    continue
                for d in r['mf']:
                    pairs += 1
                    flags = []
                    if any(r2['mir'] % d == 0 for r2 in R[other]):
                        flags.append('cross')
                    if any(r2['mir'] % d == 0 for r2 in R[side] if r2['q'] != r['q']):
                        flags.append('same')
                    if A % d == 0 or B % d == 0 or any(L % d == 0 for L in earlier_legs):
                        flags.append('pin')
                    if any(M % d == 0 for M in earlier_mirrors):
                        flags.append('carry')
                    key = '+'.join(flags) if flags else 'private'
                    cls[key] = cls.get(key, 0) + 1
        earlier_legs += [Y - 1, Y + 1]
        earlier_mirrors += [r['mir'] for s2 in R for r in R[s2]]
say(f"P2 exchange law: {ex_checks} ordered pairs of distinct rows of one leg; exceptions (incl. cplus(x, t) = leg "
    f"column) {ex_exc}")
say(f"P2 two-leg sum (1-6x)(1-6t) + (1-6x')(1-6t') = 2: exceptions {sum_exc}")
say(f"P2 cross law: {cross_checks} checks; d divides the other mirror in {cross_hits}; exceptions {cross_exc}")
priv = cls.get('private', 0)
say(f"P3 prime factors d >= 5 of composite mirror slots, levels 1, 2, as (row, d) pairs: {pairs}; private {priv} "
    f"({priv / pairs:.4f})")
say("P3 table (flags -> pairs):")
for key in sorted(cls, key=lambda k: -cls[k]):
    say(f"  {key}: {cls[key]}")
with open("session116_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
