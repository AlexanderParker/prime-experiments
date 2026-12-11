"""Session 115: the carry of mirror-slot factors from level-1 rows to the rows of levels 1 and 2, full counts at
levels 1, 2, and level 3 of the bases with no edge at levels 1, 2.

Signed row ps = 1 - 6y, cofactor c = 1 - 6t. Minus leg: -(Y - 1) = ps * c; plus leg: Y + 1 = ps * c.
Carry: a prime d | ps - 2 of a level-k row has Y_k = h mod d, h = 12t - 1 (minus) or 1 - 12t (plus); for a row
(ps', t') of Y_(k+j): d | ps' - 2 iff d | 12t' - (T^j(h) + 1) (minus) or d | (T^j(h) - 1) + 12t' (plus), when d is
coprime to c'. Levels 1 and 2 are factored completely; level 3 by factorint with a trial limit and the cap printed."""
import sys
import time
from sympy import isprime, factorint

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def rows(Y):
    res = []
    for s, leg, Ls in ((-1, Y - 1, 1 - Y), (1, Y + 1, Y + 1)):
        for q in sorted(factorint(leg).keys()):
            ps = q if q % 6 == 1 else -q
            c = Ls // ps
            res.append((s, q, ps, (1 - ps) // 6, c, (1 - c) // 6))
    return res


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
nrows = nprime = 0
edges = []
carry_exc = carry_checks = carry_hits = 0
for n in bases:
    X = 6 * n
    Y1, Y2 = T(X), T(T(X))
    R1, R2 = rows(Y1), rows(Y2)
    for k, R in ((1, R1), (2, R2)):
        for (s, q, ps, y, c, t) in R:
            nrows += 1
            if isprime(abs(2 - ps)):
                nprime += 1
                if q > X + 2:
                    edges.append((n, k, q))
    for (s, q, ps, y, c, t) in R1:
        h = 12 * t - 1 if s == -1 else 1 - 12 * t
        for d in factorint(abs(2 - ps)):
            if d < 5:
                continue
            for j, Rj in ((0, R1), (1, R2)):
                hj = h if j == 0 else T(h)
                for (s2, q2, ps2, y2, c2, t2) in Rj:
                    if c2 % d == 0 or (j == 0 and q2 == q):
                        continue
                    carry_checks += 1
                    pred = ((12 * t2 - (hj + 1)) % d == 0) if s2 == -1 else (((hj - 1) + 12 * t2) % d == 0)
                    act = (ps2 - 2) % d == 0
                    carry_hits += act
                    carry_exc += pred != act
eb = sorted({e[0] for e in edges})
say(f"P3 full factoring, levels 1, 2: rows {nrows}; prime mirror slots {nprime}; edges above R {len(edges)} at "
    f"{len(eb)} bases")
say(f"P3 bases without an edge at levels 1, 2: {[n for n in bases if n not in eb]}")
say(f"P2 carry checks (level-1 mirror primes d against rows of levels 1 and 2): {carry_checks}; d divides the "
    f"mirror slot in {carry_hits}; exceptions {carry_exc}")

# P4: level 3 of the bases with no edge at levels 1, 2
LIM = 10 ** 7
say(f"P4 level 3, factorint(leg, limit={LIM}); a composite cofactor left after the limit is printed as a cap")
gain = []
for n in [n for n in bases if n not in eb]:
    X = 6 * n
    Y3 = T(T(T(X)))
    found = []
    caps = []
    for s, leg, Ls in ((-1, Y3 - 1, 1 - Y3), (1, Y3 + 1, Y3 + 1)):
        f = factorint(leg, limit=LIM)
        for q in sorted(f):
            if isprime(q):
                ps = q if q % 6 == 1 else -q
                mp = isprime(abs(2 - ps))
                found.append(('-' if s == -1 else '+', q if q < 10 ** 15 else f"{len(str(q))} digits", (1 - ps) // 6 // 27
                              if (1 - ps) // 6 % 27 == 0 else 'X', 'mirror prime' if mp else ''))
                if mp and q > X + 2:
                    gain.append((n, q))
            else:
                caps.append(('-' if s == -1 else '+', f"{len(str(q))}-digit composite cofactor"))
    say(f"  n = {n}: rows {found}; caps {caps}")
gb = sorted({g[0] for g in gain})
say(f"P4 bases gaining an edge at level 3 (rows found): {len(gb)} {gb}; edges {gain}")
with open("session115_out.txt", "w") as fo:
    fo.write("\n".join(out) + "\n")
