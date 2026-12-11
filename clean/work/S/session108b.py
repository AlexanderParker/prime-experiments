"""Session 108, B: the r = 2 twin pair 4 * 3^15 -+ 1 (n' = 2 * 3^14, a = 14). By K69 two_gear its basin is read on
the neighbors of the base pair alone: n -> n' through q = 6n' + eps iff (R | q) = 1 and (L | q) = eps
(L = 6n - 2, R = 6n + 2, 6n + 2 < q). Check against the direct orbit for every twin base n <= 300, and list which of
the 10 bases without an edge below 10^6 it collects."""
from sympy import isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def leg(x, q):
    x %= q
    if x == 0:
        return 0
    return 1 if pow(x, (q - 1) // 2, q) == 1 else -1


n2 = 2 * 3 ** 14
a = 14
gears = [(6 * n2 - 1, -1), (6 * n2 + 1, 1)]
say(f"pair: n' = {n2}, members {gears[0][0]}, {gears[1][0]}, both prime: {all(isprime(g) for g, _ in gears)}")
bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
without = [30, 33, 100, 103, 137, 143, 170, 172, 242, 247]
mis = 0
coll = {}
for n in bases:
    for q, eps in gears:
        y = 6 * n % q
        e = False
        for k in range(1, a + 1):
            y = (y * y * y - 3 * y) % q
            if y == 1 or y == q - 1:
                e = (k, 1 if y == 1 else -1)
                break
        pred = leg(6 * n + 2, q) == 1 and leg(6 * n - 2, q) == eps
        mis += bool(e) != pred
        if e:
            coll.setdefault(n, []).append((q, e[0]))
say(f"direct orbit against the neighbor characters, 55 bases x 2 gears: mismatches {mis}")
say(f"bases collected by the pair: {len(coll)} of {len(bases)}")
say(f"  {sorted(coll.items())}")
say(f"the 10 bases without an edge below 10^6 collected here: {[n for n in without if n in coll]}")
with open("session108b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
