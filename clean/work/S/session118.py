"""Session 118: a private mirror-slot prime d across the forest of bases.

P2: S_d = {m mod d : d | T^j(6m) -+ 1 for some j}, by brute force for every distinct private d < 1500: per level and
    leg counts against 3^j (j <= s - 1, s = v3(d^2 - 1)) and 0 beyond; tau(m) = 36m^3 - 3m maps level j onto j - 1,
    three to one.
P3: the 543 never-reached private pairs of S117 (S116 private set minus the 104 same-level rows, minus the one
    later-reached pair) against
    - the tower points tau^i(n), i = 1..3,
    - the successors n' of n (edges at levels 1, 2 in range, the 10 level-3 edges of S115/S116, 30 -> 367335),
    - the self class: twin bases m <= 200000, m = n mod 2(9n^2 - 1), m != n,
    - the transfers C_a(n): ord(u_n) = 2^e 3^b r; a = r 2^max(e-1,0); check T^(b-1)(V_a(6n)) = -+1 mod d, and 6 | V_a(6n)
      for odd a.
    Baseline for a base residue drawn without a tie: |S_d| / d = (3^s - 1) / d; for a twin base, which avoids the two`n    level-0 classes 6m = +-1 mod d, (3^s - 3) / (d - 2).
P4: twin bases n <= 3000, level 1 (complete factoring), primes 5 <= d <= 97: is "d divides the mirror slot of some
    level-1 row of n" constant on each class n mod d?"""
import time
from sympy import isprime, factorint, jacobi_symbol, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def v(m, p):
    c = 0
    while m % p == 0:
        m //= p
        c += 1
    return c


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
        return None
    N = d - e
    m = N
    for p in factorint(N):
        while m % p == 0 and lucV(c, m // p, d) == 2:
            m //= p
    return m


def is_row(c, d):
    o = order(c, d)
    if o is None:
        return False
    return v(o, 3) >= 1 and o == 2 ** min(v(o, 2), 1) * 3 ** v(o, 3) and v(o, 2) <= 1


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
succ = {n: [] for n in bases}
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
                    if r['q'] > 6 * n + 2:
                        succ[n].append(((r['q'] + 1) // 6 if r['q'] % 6 == 5 else (r['q'] - 1) // 6, k))
                    continue
                for d in r['mf']:
                    shared = (any(r2['mir'] % d == 0 for r2 in R[other])
                              or any(r2['mir'] % d == 0 for r2 in R[side] if r2['q'] != r['q'])
                              or A % d == 0 or B % d == 0 or any(L % d == 0 for L in earlier_legs)
                              or any(M % d == 0 for M in earlier_mirrors)
                              or (Y - 1) % d == 0 or (Y + 1) % d == 0)
                    if not shared:
                        private.append((n, k, side, r['q'], r['t'], d))
        earlier_legs += [Y - 1, Y + 1]
        earlier_mirrors += [r['mir'] for s2 in R for r in R[s2]]
for n, q in [(18, 72253), (18, 4051), (103, 807639013), (143, 187009397), (182, 5021), (192, 2269), (192, 1621),
             (217, 1619), (238, 21061), (238, 2411207)]:
    succ[n].append(((q + 1) // 6 if q % 6 == 5 else (q - 1) // 6, 3))
succ[30].append((367335, 4))
never = []
later = []
for p in private:
    o = order(6 * p[0], p[5])
    (later if (o is not None and v(o, 3) >= 1 and v(o, 2) <= 1 and o == 2 ** v(o, 2) * 3 ** v(o, 3)) else never).append(p)
say(f"private pairs (S116 set minus same-level rows): {len(private)}; reached by the tower of n: {len(later)}; "
    f"never reached: {len(never)}  [{round(time.time() - t0)} s]")
say(f"successor edges used: {sum(len(s) for s in succ.values())} at {sum(1 for s in succ.values() if s)} bases")

# P2
say("P2 S_d by brute force, every distinct private d < 1500: d, s = v3(d^2-1), residues per level j (plus leg / "
    "minus leg), |S_d|, tree check")
p2_exc = 0
ds = sorted({p[5] for p in private if p[5] < 1500})
for d in ds:
    s = v(d * d - 1, 3)
    lev = {}
    for m in range(d):
        c = 6 * m % d
        for j in range(30):
            if c == d - 1:
                lev[m] = (j, '+')
                break
            if c == 1:
                lev[m] = (j, '-')
                break
            c = T(c) % d
    cnt = {}
    for m, key in lev.items():
        cnt[key] = cnt.get(key, 0) + 1
    exc = 0
    for j in range(30):
        for leg in '+-':
            if cnt.get((j, leg), 0) != (3 ** j if j <= s - 1 else 0):
                exc += 1
    pre = {}
    for m, (j, leg) in lev.items():
        if j >= 1:
            tm = (36 * m ** 3 - 3 * m) % d
            if lev.get(tm) != (j - 1, leg):
                exc += 1
            pre[tm] = pre.get(tm, 0) + 1
    for m, (j, leg) in lev.items():
        if j <= s - 2 and pre.get(m, 0) != 3:
            exc += 1
    p2_exc += exc
    levels = ' '.join(f"{cnt.get((j, '+'), 0)}/{cnt.get((j, '-'), 0)}" for j in range(s))
    say(f"  d = {d}: s = {s}; levels 0..{s - 1}: {levels}; |S_d| = {len(lev)} (3^s - 1 = {3 ** s - 1}); "
        f"exceptions {exc}")
say(f"P2 total exceptions over {len(ds)} gears: {p2_exc}")

# P3
N2 = 200000
sieve = bytearray([1]) * (6 * N2 + 2)
sieve[0] = sieve[1] = 0
for i in range(2, int((6 * N2 + 2) ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
twins = [m for m in range(1, N2 + 1) if sieve[6 * m - 1] and sieve[6 * m + 1]]
tower_rows = 0
sc_obs = sc_base = sc_checks = sc_b1 = 0
ss_obs = ss_base = ss_checks = ss_b1 = 0
tr_b1 = tr_b2 = tr_odd = tr_exc = 0
succ_hits = []
for (n, k, side, q, t, d) in never:
    s = v(d * d - 1, 3)
    base = (3 ** s - 1) / d
    base1 = (3 ** s - 3) / (d - 2)
    m = n
    for i in range(1, 4):
        m = 36 * m ** 3 - 3 * m
        if is_row(6 * m % d, d):
            tower_rows += 1
    for (n2, lv) in succ[n]:
        sc_checks += 1
        sc_base += base
        sc_b1 += base1
        if is_row(6 * n2 % d, d):
            sc_obs += 1
            succ_hits.append((n, k, q, d, n2, lv))
    mod = 2 * (9 * n * n - 1)
    for m2 in twins:
        if m2 != n and (m2 - n) % mod == 0:
            ss_checks += 1
            ss_base += base
            ss_b1 += base1
            if is_row(6 * m2 % d, d):
                ss_obs += 1
    o = order(6 * n, d)
    e, b = v(o, 2), v(o, 3)
    r = o // (2 ** e * 3 ** b)
    if b >= 1:
        tr_b1 += 1
        tr_b2 += (b >= 2)
        a = r * 2 ** max(e - 1, 0)
        c = lucV(6 * n, a, d)
        for _ in range(b - 1):
            c = T(c) % d
        want = 1 if min(e, 1) == 1 else d - 1
        if c != want:
            tr_exc += 1
        if a % 2 == 1:
            tr_odd += 1
            if lucV(6 * n, a, 6 * d) % 6:
                tr_exc += 1
P = len(never)
say(f"P3 tower points tau^i(n), i = 1..3: d is a row in {tower_rows} of {3 * P} checks")
say(f"P3 successors: {sc_checks} (pair, successor) checks; d is a row of n' in {sc_obs}; baseline sum of |S_d|/d = "
    f"{sc_base:.2f}; twin baseline (a twin base avoids the two level-0 classes) sum of (3^s - 3)/(d - 2) = {sc_b1:.2f}")
say("P3 successor hits in full (base n, row level k, row prime, d, successor n', edge level):")
for h in succ_hits:
    say(f"  {h}")
say(f"P3 self class (twin bases m <= {N2}, m = n mod 2(9n^2-1), m != n): {ss_checks} checks; d is a row of m in "
    f"{ss_obs}; baseline {ss_base:.2f}; twin baseline {ss_b1:.2f}")
say(f"P3 transfers: v3(ord) >= 1 in {tr_b1} of {P} ({tr_b1 / P:.4f}); v3(ord) >= 2 (a row at level >= 1) in "
    f"{tr_b2}; odd integer transfer (e <= 1) in {tr_odd}; transfer_row / six_odd exceptions {tr_exc}  "
    f"[{round(time.time() - t0)} s]")

# P4
tb = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]
mirs = {}
for n in tb:
    Y = T(6 * n)
    ms = []
    for leg in (Y - 1, Y + 1):
        for q in factorint(leg):
            if q >= 5:
                ps = q if q % 6 == 1 else -q
                ms.append((q, abs(2 - ps)))
    mirs[n] = ms
say(f"P4 twin bases n <= 3000: {len(tb)}; level 1, complete factoring  [{round(time.time() - t0)} s]")
say("P4 per gear d: classes n mod d occupied, mixed (both values), always a target, never a target")
nomix = []
for d in primerange(5, 98):
    cl = {}
    for n in tb:
        f = any(M % d == 0 for q, M in mirs[n] if q != d)
        cl.setdefault(n % d, set()).add(f)
    mixed = sum(1 for s_ in cl.values() if len(s_) == 2)
    yes = sum(1 for s_ in cl.values() if s_ == {True})
    no = sum(1 for s_ in cl.values() if s_ == {False})
    if mixed == 0:
        nomix.append(d)
    say(f"  d = {d}: occupied {len(cl)}, mixed {mixed}, always {yes}, never {no}")
say(f"P4 gears with no mixed class: {nomix}  [{round(time.time() - t0)} s]")
with open("session118_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
