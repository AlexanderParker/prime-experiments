"""Session 105, D8 and D9: the low columns of the one tree at levels 1 and 2, and the path to the base column.
Same tree as session105.py (rows signed 1 mod 6; steps: every signed divisor of the mirror slot), same DFS order and
caps (20000 rows, 120 s per base, sympy factorint with search bound 10^7 at level 2)."""
import time
from sympy import factorint, isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def signed(q):
    return q if q % 6 == 1 else -q


def divisors_from(f):
    ds = [1]
    for p, e in f.items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return [d for d in ds if d > 1]


FAC = {}


def factors(m, limit):
    m = abs(m)
    if (m, limit) not in FAC:
        FAC[(m, limit)] = factorint(m, limit=limit) if limit else factorint(m)
    return FAC[(m, limit)]


def tree(Y, cap, limit, tcap):
    seen = {1 - Y: None, 1 + Y: None}
    stack = list(seen)
    ts = time.time()
    done = True
    while stack:
        d = stack.pop()
        for e in [signed(q) for q in divisors_from(factors(2 - d, limit))]:
            if e not in seen:
                seen[e] = d
                stack.append(e)
        if len(seen) > cap or time.time() - ts > tcap:
            done = False
            break
    return seen, done


twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
shares = {1: {50: [], 300: [], 1000: []}, 2: {50: [], 300: [], 1000: []}}
d9 = []
for n in twins:
    Y1 = T(6 * n)
    for K, Y, lim in ((1, Y1, 0), (2, T(Y1), 10 ** 7)):
        S, done = tree(Y, 20000, lim, 120)
        cols = {abs((1 - d) // 6) for d in S}
        for L in (50, 300, 1000):
            shares[K][L].append(sum(1 for y in range(1, L + 1) if y in cols) / L)
        if K == 2 and len(d9) < 12 and n in cols:
            target = 1 - 6 * n if 1 - 6 * n in S else 1 + 6 * n
            path = []
            e = target
            while e is not None:
                path.append(e)
                e = S[e]
            path = path[::-1]
            frm = path[-2]
            d9.append((n, frm))
            say(f"D9 n={n}: path to the base column ({len(path)} rows): {path}; the base row {target} is a step of "
                f"row {frm}, mirror slot {2 - frm} = {factorint(abs(2 - frm))}")
    say(f"n={n}: level-1 share (L=50, 300, 1000): {shares[1][50][-1]:.2f} {shares[1][300][-1]:.2f} "
        f"{shares[1][1000][-1]:.2f}; level-2: {shares[2][50][-1]:.2f} {shares[2][300][-1]:.2f} {shares[2][1000][-1]:.2f}")


def med(v):
    return sorted(v)[len(v) // 2]


for K in (1, 2):
    say(f"D8 level {K}: median share of columns 1..L in the tree: L=50 {med(shares[K][50]):.2f}, "
        f"L=300 {med(shares[K][300]):.2f}, L=1000 {med(shares[K][1000]):.2f}; min at L=300 {min(shares[K][300]):.2f}, "
        f"max {max(shares[K][300]):.2f}")
say(f"D9: base row reached from a row below 10^6 at {sum(1 for _, f in d9 if abs(f) < 10 ** 6)} of {len(d9)}: "
    f"{[(n, f) for n, f in d9]}")

with open("session105b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
