"""Session 121: the mirror layer in its own coordinate.
For every twin base n <= 300, X = 6n, levels k = 1, 2, every row q (prime >= 5 dividing Y_k -+ 1), the slot
s = 2 - q* (q* = +-q = 1 mod 6), completely factored; for every prime d | s: the group of u_n mod d (F: F_d*, T: torus,
P: d | X^2 - 4), N = d - 1 or d + 1, e = v3(N), the order o of u_n mod d, v3(o), the index N/o, and the class of d
(pin, leg, later, slot, private). Then the observed bins against the uniform-in-group baseline.
All factorizations are complete (python-flint fmpz.factor)."""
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


def phi_from(fd):
    r = 1
    for p, e in fd.items():
        r *= (p - 1) * p ** (e - 1)
    return r


def divide(fd, i):
    g = dict(fd)
    for p, e in fac(i).items():
        if g.get(p, 0) < e:
            return None
        g[p] -= e
        if g[p] == 0:
            del g[p]
    return g


def T(x):
    return x ** 3 - 3 * x


def order_data(X, d):
    """group, N, factorization of N, order o of u (u + 1/u = X mod d)."""
    disc = (X * X - 4) % d
    if disc == 0:
        o = 1 if X % d == 2 else 2
        return 'P', None, None, o
    leg = pow(disc, (d - 1) // 2, d)
    if leg == 1:
        grp, N = 'F', d - 1
    else:
        grp, N = 'T', d + 1
    fN = fac(N)
    o = N
    for p in fN:
        while o % p == 0 and lucV(X, o // p, d) == 2:
            o //= p
    return grp, N, fN, o


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
say(f"twin bases n <= 300: {len(bases)}")
records = []   # one per (n, k, q, d)
rowcount = 0
primeslots = []
for n in bases:
    X = 6 * n
    AB = 9 * n * n - 1
    Y1 = T(X)
    Y2 = T(Y1)
    rows = []
    for k, Y in ((1, Y1), (2, Y2)):
        for sgn, L in (('-', Y - 1), ('+', Y + 1)):
            for q in sorted(fac(L)):
                if q >= 5:
                    rows.append((k, sgn, q))
    slots = {}
    for (k, sgn, q) in rows:
        qs = q if q % 6 == 1 else -q
        slots[(k, sgn, q)] = 2 - qs
    for (k, sgn, q) in rows:
        rowcount += 1
        s = slots[(k, sgn, q)]
        fs = fac(s)
        sprime = len(fs) == 1 and list(fs.values())[0] == 1
        for d, mult in sorted(fs.items()):
            grp, N, fN, o = order_data(X, d)
            if grp == 'P':
                e = None
            else:
                e = v3(N)
            a = v3(o)
            rowlike = (o == 3 ** a or o == 2 * 3 ** a) and a >= 1
            if AB % d == 0:
                cls = 'pin'
            elif rowlike and a <= 3:
                cls = 'leg'
            elif rowlike:
                cls = 'later'
            elif any(s2 % d == 0 for key, s2 in slots.items() if key != (k, sgn, q)):
                cls = 'slot'
            else:
                cls = 'private'
            records.append(dict(n=n, k=k, sgn=sgn, q=q, s=s, d=d, mult=mult, grp=grp, N=N, fN=fN, e=e, o=o,
                                a=a, cls=cls, sprime=sprime))
            if sprime:
                primeslots.append(records[-1])

say(f"rows (levels 1, 2): {rowcount}; slot prime factors (with the row): {len(records)}")
say("")
say("TABLE: n, level k, leg, row q, slot s = 2 - q*, prime factor d^mult, group (F = F_d*, T = torus, P = pin u = +-1),"
    " e = v3(N), order o: v3(o) and index N/o, class")
cur = None
for r in records:
    key = (r['n'], r['k'], r['q'])
    if key != cur:
        cur = key
        say(f"n={r['n']} k={r['k']} leg{r['sgn']} q={r['q']} s={r['s']}" + ("  (slot prime)" if r['sprime'] else ""))
    if r['grp'] == 'P':
        say(f"    d={r['d']}^{r['mult']}  P  order {r['o']}  class {r['cls']}")
    else:
        say(f"    d={r['d']}^{r['mult']}  {r['grp']}  e={r['e']}  v3(o)={r['a']}  index={r['N'] // r['o']}  "
            f"class {r['cls']}")


def baseline(recs, label):
    recs = [r for r in recs if r['grp'] != 'P']
    if not recs:
        say(f"{label}: no factors")
        return
    # delta bins 0,1,2,>=3
    obs_d = [0, 0, 0, 0]
    exp_d = [0.0] * 4
    var_d = [0.0] * 4
    ibins = [1, 2, 3, 4, 6]
    obs_i = [0] * 6
    exp_i = [0.0] * 6
    var_i = [0.0] * 6
    obs_row = 0
    exp_row = var_row = 0.0
    for r in recs:
        e, N, fN, o = r['e'], r['N'], r['fN'], r['o']
        delta = e - r['a']
        probs = [0.0] * 4
        if e == 0:
            probs[0] = 1.0
        else:
            for dl in range(0, e + 1):
                p = 3.0 ** (-e) if dl == e else 2.0 / 3 ** (dl + 1)
                probs[min(dl, 3)] += p
        obs_d[min(delta, 3)] += 1
        for b in range(4):
            exp_d[b] += probs[b]
            var_d[b] += probs[b] * (1 - probs[b])
        ip = []
        for i in ibins:
            g = divide(fN, i)
            ip.append(phi_from(g) / N if g is not None else 0.0)
        ip.append(1 - sum(ip))
        idx = N // o
        b = ibins.index(idx) if idx in ibins else 5
        obs_i[b] += 1
        for b2 in range(6):
            exp_i[b2] += ip[b2]
            var_i[b2] += ip[b2] * (1 - ip[b2])
        pr = 2 * (3 ** e - 1) / N
        exp_row += pr
        var_row += pr * (1 - pr)
        obs_row += r['cls'] in ('leg', 'later')
    say(f"{label}: {len(recs)} factors")

    def z(o, ex, v):
        return (o - ex) / sqrt(v) if v > 0 else 0.0
    say("  3-deficit delta = e - v3(o):  " + "  ".join(
        f"[{nm}] obs {obs_d[b]} exp {exp_d[b]:.1f} z {z(obs_d[b], exp_d[b], var_d[b]):+.2f}"
        for b, nm in enumerate(['0', '1', '2', '>=3'])))
    say("  index N/o:  " + "  ".join(
        f"[{nm}] obs {obs_i[b]} exp {exp_i[b]:.1f} z {z(obs_i[b], exp_i[b], var_i[b]):+.2f}"
        for b, nm in enumerate(['1', '2', '3', '4', '6', 'other'])))
    say(f"  row of n at some level: obs {obs_row} exp {exp_row:.2f} z {z(obs_row, exp_row, var_row):+.2f}")


def ebase(recs, label):
    recs = [r for r in recs if r['grp'] != 'P']
    obs = [0, 0, 0, 0]
    pe = [0.5, 1 / 3, 1 / 9, 1 / 18]
    for r in recs:
        obs[min(r['e'], 3)] += 1
    nT = len(recs)
    say(f"{label}: {nT} factors; group depth e: " + "  ".join(
        f"[{nm}] obs {obs[b]} exp {pe[b] * nT:.1f} z {(obs[b] - pe[b] * nT) / sqrt(nT * pe[b] * (1 - pe[b])):+.2f}"
        for b, nm in enumerate(['0', '1', '2', '>=3'])))


say("")
say("BASELINE: u uniform in its group. Order bins (observed, expected, z):")
nonprime = [r for r in records if not r['sprime']]
for lab, sel in [("all non-prime-slot factors", nonprime),
                 ("  level 1", [r for r in nonprime if r['k'] == 1]),
                 ("  level 2", [r for r in nonprime if r['k'] == 2]),
                 ("  group F", [r for r in nonprime if r['grp'] == 'F']),
                 ("  group T", [r for r in nonprime if r['grp'] == 'T']),
                 ("  class private", [r for r in nonprime if r['cls'] == 'private']),
                 ("prime slots", primeslots),
                 ("  prime slots level 1", [r for r in primeslots if r['k'] == 1]),
                 ("  prime slots level 2", [r for r in primeslots if r['k'] == 2])]:
    baseline(sel, lab)
say("")
say("GROUP DEPTH e (baseline P(e=0) = 1/2, P(e=m) = 3^-m):")
ebase(nonprime, "all non-prime-slot factors")
ebase([r for r in nonprime if r['k'] == 1], "  level 1")
ebase([r for r in nonprime if r['k'] == 2], "  level 2")
ebase(primeslots, "prime slots")
say("")
say("PRIME SLOTS (twin columns): forced class check. s = 1 mod 2*3^(k+1); d = |s|:")
bad = 0
for r in primeslots:
    s, k, d = r['s'], r['k'], r['d']
    forced = (s - 1) % (2 * 3 ** (k + 1)) == 0
    if s > 0:
        ok = forced and d % 3 == 1 and (r['grp'] != 'F' or r['e'] >= k + 1)
    else:
        ok = forced and d % 3 == 2
    bad += not ok
    say(f"  n={r['n']} k={r['k']} q={r['q']} slot {s}: d mod 3 = {d % 3}, group {r['grp']}, e={r['e']}, "
        f"v3(o)={r['a']}, index={r['N'] // r['o'] if r['N'] else '-'}, class {r['cls']}, "
        f"above n: {abs(r['s']) > 6 * r['n'] + 1}")
say(f"  prime slots {len(primeslots)}, forced-class exceptions {bad}")
say("")
cnt = {}
for r in records:
    cnt[r['cls']] = cnt.get(r['cls'], 0) + 1
say("CLASS COUNTS among slot factors: " + ", ".join(f"{c} {cnt.get(c, 0)}" for c in
                                                    ['pin', 'leg', 'later', 'slot', 'private']))
for c in ['pin', 'leg', 'later', 'slot']:
    ds = sorted({r['d'] for r in records if r['cls'] == c})
    say(f"  {c}: distinct d {len(ds)}: {ds}")
with open("session121_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
