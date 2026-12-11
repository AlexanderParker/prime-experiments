"""Session 121c: the slot factors against the exact null "n mod d uniform among twin-compatible residues".
For a prime d >= 5 and X uniform over the d - 2 residues X != +-1 mod d (a twin base has d not dividing 6n -+ 1 when
d != 6n -+ 1), the trace X determines a pair {u, 1/u}:
  X = +-2: pin (2 residues);
  otherwise u lies in F_d* (N = d - 1) or the torus (N = d + 1); each order m > 2 dividing N carries phi(m)/2 traces;
  the traces of order 3 and 6 (X = -1, 1) are the excluded residues.
So the exact null for one d: P(pin) = 2/(d-2); P(group G, order m) = phi(m)/(2(d-2)) for m | N_G, m > 2, m not 3, 6.
Tested on every slot factor of session121 except the rows with cofactor c = 1 (their slot is the opposite leg, law
L82.1), and except d = 6n -+ 1 (where X = -+1 is allowed). Bins: class (pin, row of n at a level >= 1, neither);
among 'neither': e = v3(N) of the group (0, 1, 2, >=3), the 3-deficit, the index N/o (1, 2, 3, 4, 6, other)."""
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


def phi(fd):
    r = 1
    for p, e in fd.items():
        r *= (p - 1) * p ** (e - 1)
    return r


def divisors(fd):
    ds = [({}, 1)]
    for p, e in fd.items():
        ds = [({**f, p: i} if i else f, m * p ** i) for f, m in ds for i in range(e + 1)]
    return ds


def order_data(X, d):
    disc = (X * X - 4) % d
    if disc == 0:
        return 'P', None, None, None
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


def isrow(o):
    a = v3(o)
    return a >= 1 and (o == 3 ** a or o == 2 * 3 ** a)


cache = {}


def null(d):
    """probabilities: pin, row, and for 'neither': e-bins, delta-bins, index-bins (joint with neither)."""
    if d in cache:
        return cache[d]
    tot = d - 2
    res = {'pin': 2 / tot, 'row': 0.0, 'e': [0.0] * 4, 'dl': [0.0] * 4, 'ix': [0.0] * 6}
    for N in (d - 1, d + 1):
        fN = fac(N)
        e = v3(N)
        for fm, m in divisors(fN):
            if m <= 2 or m in (3, 6):
                continue
            w = phi(fm) / 2 / tot
            if isrow(m):
                res['row'] += w
                continue
            res['e'][min(e, 3)] += w
            res['dl'][min(e - v3(m), 3)] += w
            i = N // m
            res['ix'][[1, 2, 3, 4, 6].index(i) if i in (1, 2, 3, 4, 6) else 5] += w
    cache[d] = res
    return res


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
facs = []
skipped_c1 = skipped_tw = 0
for n in bases:
    X = 6 * n
    AB = 9 * n * n - 1
    Y1 = T(X)
    Y2 = T(Y1)
    for k, Y in ((1, Y1), (2, Y2)):
        for L in (1 - Y, Y + 1):
            for q in fac(L):
                if q < 5:
                    continue
                qs = q if q % 6 == 1 else -q
                c = L // qs
                s = 2 - qs
                for d in fac(s):
                    if c == 1:
                        skipped_c1 += 1
                        continue
                    if d in (6 * n - 1, 6 * n + 1):
                        skipped_tw += 1
                        continue
                    grp, N, fN, o = order_data(X, d)
                    facs.append(dict(n=n, k=k, d=d, grp=grp, N=N, o=o, pin=AB % d == 0,
                                     row=(grp != 'P' and isrow(o))))
say(f"slot factors tested {len(facs)}; skipped: rows with c = 1 ({skipped_c1} factors), d = 6n -+ 1 ({skipped_tw})")


def test(sel, label):
    say(f"{label}: {len(sel)} factors")
    cls_o = [sum(r['pin'] for r in sel), sum(r['row'] and not r['pin'] for r in sel),
             sum(not r['pin'] and not r['row'] for r in sel)]
    cls_p = [[null(r['d'])['pin'] for r in sel], [null(r['d'])['row'] for r in sel],
             [1 - null(r['d'])['pin'] - null(r['d'])['row'] for r in sel]]

    def line(names, obs, plist):
        parts = []
        for nm, o, ps in zip(names, obs, plist):
            ex = sum(ps)
            var = sum(p * (1 - p) for p in ps)
            z = (o - ex) / sqrt(var) if var > 0 else 0.0
            parts.append(f"[{nm}] obs {o} exp {ex:.1f} z {z:+.2f}")
        return "  ".join(parts)
    say("  class:  " + line(['pin', 'row', 'neither'], cls_o, cls_p))
    nei = [r for r in sel if not r['pin'] and not r['row']]
    # conditional on neither
    for key, names in (('e', ['0', '1', '2', '>=3']), ('dl', ['0', '1', '2', '>=3']),
                       ('ix', ['1', '2', '3', '4', '6', 'other'])):
        obs = [0] * len(names)
        plist = [[] for _ in names]
        for r in nei:
            nl = null(r['d'])
            tot = sum(nl[key])
            for b in range(len(names)):
                plist[b].append(nl[key][b] / tot)
            N, o = r['N'], r['o']
            if key == 'e':
                b = min(v3(N), 3)
            elif key == 'dl':
                b = min(v3(N) - v3(o), 3)
            else:
                i = N // o
                b = [1, 2, 3, 4, 6].index(i) if i in (1, 2, 3, 4, 6) else 5
            obs[b] += 1
        lab = {'e': 'group depth e', 'dl': '3-deficit', 'ix': 'index N/o'}[key]
        say(f"  {lab} (given neither):  " + line(names, obs, plist))


test(facs, "all")
test([r for r in facs if r['k'] == 1], "level 1")
test([r for r in facs if r['k'] == 2], "level 2")
test([r for r in facs if r['d'] < 1000], "d < 1000")
test([r for r in facs if r['d'] >= 1000], "d >= 1000")
with open("session121c_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
