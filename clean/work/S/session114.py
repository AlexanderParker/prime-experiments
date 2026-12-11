"""Session 114: the rows of levels 1, 2 of the 55 twin bases n <= 300 and their mirror slots.

Row q (prime >= 5) of level k divides a leg Y -+ 1, Y = T^k(6n). Signed row q* = +-q = 1 mod 6, q* = 1 - 6y; mirror slot
p* = 2 - q* = 1 + 6y. Signed leg L* = Y + 1 (plus) or 1 - Y (minus); cofactor c* = L* / q* = 1 - 6t.
Checks: 3^k | y; p* = 1 mod 2 * 3^(k+1); pins Y = delta mod d; the pin law; edges 3^k | n'; the smallest prime of each
mirror slot and whether it is a pin prime."""
from sympy import isprime, factorint, primerange

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


SMALL = list(primerange(5, 10 ** 6))


def smallest(p):
    for l in [2, 3] + SMALL:
        if l * l > p:
            return 'prime'
        if p % l == 0:
            return l
    return 'prime' if isprime(p) else '>1e6'


def rows_of(leg, k):
    if k == 1:
        return sorted(factorint(leg).keys())
    M = 3 ** (k + 1)
    fs, rest = [], leg
    for q in SMALL:
        if q % M in (1, M - 1) and rest % q == 0:
            fs.append(q)
            while rest % q == 0:
                rest //= q
    if rest > 1 and isprime(rest):
        fs.append(rest)
    return fs


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
col_exc = cls_exc = pinval_exc = pin_exc = edge_exc = 0
pin_checks = 0
table = []
edges = []
small_pin = small_free = mirror_prime = mirror_big = 0
for n in bases:
    X = 6 * n
    A, B = 3 * n + 1, 3 * n - 1
    pins = {}  # prime d -> delta
    for d in factorint(A):
        if d >= 5:
            pins[d] = -2
    for d in factorint(B):
        if d >= 5:
            pins[d] = 2
    pins[X - 1] = -2
    pins[X + 1] = 2
    Y = X
    for k in (1, 2):
        Y = T(Y)
        M2 = 2 * 3 ** (k + 1)
        for d, delta in pins.items():
            if (Y - delta) % d:
                pinval_exc += 1
        level_rows = []
        for s, leg in ((-1, Y - 1), (1, Y + 1)):
            Ls = Y + 1 if s == 1 else 1 - Y
            for q in rows_of(leg, k):
                qs = q if q % 6 == 1 else -q
                y = (1 - qs) // 6
                if y % 3 ** k:
                    col_exc += 1
                ps = 2 - qs
                if (ps - 1) % M2:
                    cls_exc += 1
                cs = Ls // qs
                t = (1 - cs) // 6
                for d, delta in pins.items():
                    if cs % d == 0:
                        continue
                    pin_checks += 1
                    pred = (12 * t - (delta + 1)) % d == 0 if s == -1 else ((delta - 1) + 12 * t) % d == 0
                    if pred != (ps % d == 0):
                        pin_exc += 1
                p = abs(ps)
                sm = smallest(p)
                above = q > X + 2
                edge = above and sm == 'prime'
                if edge:
                    n2 = abs(y)
                    edges.append((n, k, '-' if s == -1 else '+', q, n2))
                    if n2 % 3 ** k:
                        edge_exc += 1
                pin = isinstance(sm, int) and sm in pins
                if sm == 'prime':
                    mirror_prime += 1
                elif sm == '>1e6':
                    mirror_big += 1
                elif pin:
                    small_pin += 1
                else:
                    small_free += 1
                table.append((n, k, '-' if s == -1 else '+', q, y // 3 ** k, p if p < 10 ** 12 else f"{len(str(p))} digits",
                              sm, 'pin' if pin else '', 'above R' if above else 'below R'))
            level_rows.append(q)
        for d in [q for q in rows_of(Y - 1, k) if q < 10 ** 12]:
            pins[d] = -2
        for d in [q for q in rows_of(Y + 1, k) if q < 10 ** 12]:
            pins[d] = 2
say(f"rows: {len(table)}")
say(f"P2 column 3^k | y exceptions: {col_exc}; mirror p* = 1 mod 2*3^(k+1) exceptions: {cls_exc}")
say(f"P2 pin value Y = delta mod d exceptions: {pinval_exc}; pin law exceptions: {pin_exc} of {pin_checks} checks")
say(f"P2 edges (twin member above R) at levels 1, 2: {len(edges)}; 3^k | n' exceptions: {edge_exc}")
say(f"edges: {edges}")
comp = small_pin + small_free
say(f"P3 mirror slots: prime {mirror_prime}; composite with smallest prime a pin {small_pin}, a free prime "
    f"{small_free}; composite with no prime below 10^6 {mirror_big}; pin share of found smallest primes "
    f"{small_pin / comp:.4f}")
say("table (n, level, leg, row q, y / 3^k, mirror slot p, smallest prime of p, pin, above R):")
for r in table:
    say(f"  {r}")
with open("session114_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
