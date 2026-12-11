"""Session 119c.
P3b: the P3 rates of session119.py restricted to rows q > 1000, and the 12 most frequent rows of levels 1, 2 with
     their mirror slots.
P5:  edges read by residue (K80 edge_of_residue). For every twin base n' <= 10^7 with 3 | n', both members q and every
     level 1 <= k <= v3(n'): q is a row of base n at level k iff T^k(6n) = +-1 mod q. Every edge n -> n' with
     n' <= 10^7 is found this way, at every level. Checked against the edges of levels 1, 2 found by complete
     factoring."""
import time
from sympy import isprime, factorint

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


t0 = time.time()
bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
legs = []
fact_edges = set()
freq = {}
for n in bases:
    Y = 6 * n
    for k in (1, 2):
        Y = T(Y)
        for side, leg, Ls in (('-', Y - 1, 1 - Y), ('+', Y + 1, Y + 1)):
            qs = []
            for q in factorint(leg):
                if q < 5:
                    continue
                ps = q if q % 6 == 1 else -q
                qs.append(ps)
                freq[ps] = freq.get(ps, 0) + 1
                if q > 6 * n + 2 and isprime(abs(2 - ps)):
                    fact_edges.add((n, (q + 1) // 6 if q % 6 == 5 else (q - 1) // 6, k))
            legs.append((n, k, side, Ls, qs))

say("P3b legs with at least 3 rows prime to d, rows q > 1000 only; rate of q* = 2 mod d, by L* mod d")
for d in (5, 7, 11, 13):
    tab = {}
    for (n, k, side, Ls, qs) in legs:
        rr = [q % d for q in qs if q % d and abs(q) > 1000]
        if len([q for q in qs if q % d]) < 3 or not rr:
            continue
        a = tab.setdefault(Ls % d, [0, 0])
        a[0] += len(rr)
        a[1] += sum(1 for r in rr if r == 2)
    say(f"  d = {d} (1/(d-1) = {1 / (d - 1):.4f}):")
    for key in sorted(tab):
        tot, hit = tab[key]
        say(f"    L* = {key} mod {d}: rows {tot}, q* = 2: {hit}, rate {hit / tot:.4f}"
            f"{'' if tot >= 30 else ' (fewer than 30 rows)'}")
say("P3b the 12 most frequent rows of levels 1, 2 (signed q*, legs containing it, mirror slot 2 - q* factored)")
for ps, c in sorted(freq.items(), key=lambda kv: -kv[1])[:12]:
    say(f"  q* = {ps}: {c} legs; mirror slot {2 - ps} = {factorint(abs(2 - ps))}")
say(f"  distinct row primes: {len(freq)}; rows counted with repetition: {sum(freq.values())}")

N = 10 ** 7
L = 6 * N + 2
sieve = bytearray([1]) * (L + 1)
sieve[0] = sieve[1] = 0
for i in range(2, int(L ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
twin3 = [m for m in range(3, N + 1, 3) if sieve[6 * m - 1] and sieve[6 * m + 1]]
say(f"P5 twin bases n' <= {N} with 3 | n': {len(twin3)}  [{round(time.time() - t0)} s]")
res_edges = {n: [] for n in bases}
for m in twin3:
    j = v3(m)
    for q in (6 * m - 1, 6 * m + 1):
        for n in bases:
            if n >= m:
                break
            c = 6 * n % q
            for k in range(1, j + 1):
                c = (c * c * c - 3 * c) % q
                if c == 1 or c == q - 1:
                    res_edges[n].append((m, k, q))
                    break
say(f"P5 residue scan done  [{round(time.time() - t0)} s]")
res12 = {(n, m, k) for n in bases for (m, k, q) in res_edges[n] if k <= 2}
fe = {e for e in fact_edges if e[1] <= N}
say(f"P5 levels 1, 2 with n' <= {N}: factoring edges {len(fe)}, residue edges {len(res12)}; "
    f"only by factoring {sorted(fe - res12)}; only by residue {sorted(res12 - fe)}")
three = sum(1 for n in bases for (m, k, q) in res_edges[n] if m % 3 ** k)
say(f"P5 edges with 3^k not dividing n' (edge_three): {three}")
say("P5 per base: edges found with n' <= 10^7 at every level (count), and the first edge (n', level, row q)")
for n in bases:
    e = sorted(res_edges[n])
    lv = {}
    for (m, k, q) in e:
        lv[k] = lv.get(k, 0) + 1
    first = e[0] if e else None
    say(f"  n = {n}: {len(e)} edges, by level {dict(sorted(lv.items()))}; first {first}")
say("P5 the 6 bases without an edge through level 4: all edges found with n' <= 10^7")
for n in (38, 137, 170, 172, 213, 247):
    say(f"  n = {n}: {sorted(res_edges[n]) if res_edges[n] else 'none'}")
say(f"  [{round(time.time() - t0)} s]")
with open("session119c_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
