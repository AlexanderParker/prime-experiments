"""Session 119: the split of a leg mod d. Rows of levels 1, 2 of the 55 twin bases n <= 300 (complete factoring).
P2: the class law q* = 1 mod 2 * 3^(k+1); the residues of q* mod d (d prime, 5..97, d not dividing q) cover the units.
P3: for d = 5, 7, 11, 13 and legs with at least 3 rows prime to d, the rate of q* = 2 mod d among those rows, by the
    class of L* mod d."""
from sympy import isprime, factorint, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
legs = []
for n in bases:
    Y = 6 * n
    for k in (1, 2):
        Y = T(Y)
        for side, leg, Ls in (('-', Y - 1, 1 - Y), ('+', Y + 1, Y + 1)):
            qs = [q if q % 6 == 1 else -q for q in factorint(leg) if q >= 5]
            legs.append((n, k, side, Ls, qs))
rows = [(k, q) for (n, k, side, Ls, qs) in legs for q in qs]
exc = sum(1 for (k, q) in rows if (q - 1) % (2 * 3 ** (k + 1)))
say(f"P2 rows of levels 1, 2: {len(rows)}; class law q* = 1 mod 2 * 3^(k+1): exceptions {exc}")
say("P2 per gear d: rows prime to d, distinct unit residues of q* mod d (of d - 1), missing residues")
short = []
for d in primerange(5, 98):
    rs = [q % d for (k, q) in rows if q % d]
    cov = set(rs)
    miss = sorted(set(range(1, d)) - cov)
    if miss:
        short.append(d)
    say(f"  d = {d}: rows {len(rs)}, residues {len(cov)} of {d - 1}, missing {miss}")
say(f"P2 gears missing a unit residue: {short}")
say("P3 legs with at least 3 rows prime to d; rate of q* = 2 mod d among those rows, by L* mod d")
for d in (5, 7, 11, 13):
    tab = {}
    for (n, k, side, Ls, qs) in legs:
        rr = [q % d for q in qs if q % d]
        if len(rr) < 3:
            continue
        key = Ls % d
        a = tab.setdefault(key, [0, 0])
        a[0] += len(rr)
        a[1] += sum(1 for r in rr if r == 2)
    say(f"  d = {d} (1/(d-1) = {1 / (d - 1):.4f}):")
    for key in sorted(tab):
        tot, hit = tab[key]
        say(f"    L* = {key} mod {d}: rows {tot}, q* = 2: {hit}, rate {hit / tot:.4f}"
            f"{'' if tot >= 30 else ' (fewer than 30 rows)'}")
with open("session119_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
