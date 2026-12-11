"""Session 117: the private step targets of S116 against the base's own tower.

For each private (row, d) pair (levels 1, 2 of the 55 twin bases n <= 300, as classified in session116.py):
- the order ord(u) of the tower root u (u + 1/u = X = 6n mod d), from the complete factorization of d - (X^2-4 | d),
  using V_m(X) = u^m + u^-m = 2 mod d iff u^m = 1;
- the level and leg at which the tower reaches d (ord = 3^(j+1): plus leg of level j; 2 * 3^(j+1): minus leg), checked
  against T^j X mod d directly;
- the pinned orbit: T^i(12t - 1) (minus leg) or T^i(1 - 12t) (plus leg) against T^(k+i) X mod d, i = 0..6;
- the 2-, 3- and other parts of ord(u)."""
import time
from sympy import isprime, factorint, jacobi_symbol

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def cplus(a, b):
    return a + b - 6 * a * b


def lucV(c, m, d):
    a, b = 2 % d, c % d
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - c) % d, (b * b - 2) % d
        else:
            a, b = (a * a - 2) % d, (a * b - c) % d
    return a


def order(c, d):
    e = jacobi_symbol((c * c - 4) % d, d)
    if e == 0:
        return None, 0
    N = d - e
    m = N
    for p in factorint(N):
        while m % p == 0 and lucV(c, m // p, d) == 2:
            m //= p
    return m, e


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


t0 = time.time()
bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
private = []
for n in bases:
    X = 6 * n
    A, B = 3 * n + 1, 3 * n - 1
    earlier_legs = [X - 1, X + 1]
    earlier_mirrors = []
    Y = X
    for k in (1, 2):
        Y = T(Y)
        R = rows(Y)
        for side, other in (('-', '+'), ('+', '-')):
            for r in R[side]:
                if isprime(abs(r['mir'])):
                    continue
                for d in r['mf']:
                    shared = (any(r2['mir'] % d == 0 for r2 in R[other])
                              or any(r2['mir'] % d == 0 for r2 in R[side] if r2['q'] != r['q'])
                              or A % d == 0 or B % d == 0 or any(L % d == 0 for L in earlier_legs)
                              or any(M % d == 0 for M in earlier_mirrors))
                    if not shared:
                        private.append((n, k, side, r['q'], r['t'], d))
        earlier_legs += [Y - 1, Y + 1]
        earlier_mirrors += [r['mir'] for s2 in R for r in R[s2]]
say(f"private (row, d) pairs: {len(private)} (S116: 648)  [{round(time.time() - t0)} s]")


def v(m, p):
    c = 0
    while m % p == 0:
        m //= p
        c += 1
    return c


orb_exc = cls_exc = 0
reach = {}
never_reason = {}
v3tab = {}
reached_list = []
for (n, k, side, q, t, d) in private:
    X = 6 * n
    o, e = order(X, d)
    if o is None:
        cls_exc += 1
        continue
    a2, a3 = v(o, 2), v(o, 3)
    rest = o // (2 ** a2 * 3 ** a3)
    pin = (12 * t - 1) if side == '-' else (1 - 12 * t)
    a, b = pin % d, X % d
    for _ in range(k):
        b = T(b) % d
    for i in range(7):
        if a != b:
            orb_exc += 1
        a, b = T(a) % d, T(b) % d
    if rest == 1 and a2 <= 1 and a3 >= 1:
        j = a3 - 1
        leg = '-' if a2 == 1 else '+'
        val = X % d
        for _ in range(j):
            val = T(val) % d
        if val != (1 if leg == '-' else d - 1):
            cls_exc += 1
        rel = 'earlier' if j < k else ('same level' if j == k else 'later')
        reach[rel] = reach.get(rel, 0) + 1
        reached_list.append((n, k, side, q, d, j, leg))
    else:
        reason = ('prime >= 5 in ord' if rest > 1 else '') + (' and ' if rest > 1 and a2 >= 2 else '') + \
                 ('4 | ord' if a2 >= 2 else '')
        if not reason:
            reason = 'ord | 2'
        never_reason[reason] = never_reason.get(reason, 0) + 1
        val, seen, hit = X % d, set(), False
        while val not in seen:
            seen.add(val)
            if val in (1, d - 1, 2, d - 2):
                hit = True
            val = T(val) % d
            if len(seen) > 200000:
                break
        if hit:
            cls_exc += 1
    key = a3 - (k + 1)
    v3tab[key] = v3tab.get(key, 0) + 1
P = len(private)
say(f"P2 pinned orbit (7 levels per pair): exceptions {orb_exc}")
say(f"P2 order classification checked against T^j X mod d (and the orbit for never-reached d < 200000 states): "
    f"exceptions {cls_exc}")
nr = sum(reach.values())
say(f"P3 reached by the tower at some level: {nr} of {P} ({nr / P:.4f}); never reached: {P - nr} ({(P - nr) / P:.4f})")
say("P3 reached, by level relative to the row's level k:")
for key in ('earlier', 'same level', 'later'):
    say(f"  {key}: {reach.get(key, 0)}")
say("P3 reached pairs in full (base, row level, row leg, row prime, d, reach level j, reach leg):")
for r in reached_list:
    say(f"  {r}")
say("P3 never reached, by the part of ord(u) that keeps the orbit off +-1, +-2:")
for key in sorted(never_reason, key=lambda s: -never_reason[s]):
    say(f"  {key}: {never_reason[key]}")
say("P4 v3(ord(u)) - (k + 1) over the private pairs:")
for key in sorted(v3tab):
    say(f"  {key}: {v3tab[key]}")
low = sum(c for key, c in v3tab.items() if key < 0)
say(f"P4 v3(ord) < k + 1: {low} of {P} ({low / P:.4f})  [{round(time.time() - t0)} s]")
with open("session117_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
