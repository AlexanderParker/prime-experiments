"""Session 112: the self-class progression n' = n + 2AB t (AB = 9n^2 - 1) for twin bases n <= 300, t = 1..3000.

At each twin base n' on the progression and each gear q' = 6n' + eps': the half (AB | q') = eps'; the first 2-step
(R | q') = 1 and (L | q') = eps' (R = 6n + 2, L = 6n - 2); each prime-power part l^e || r' (r' = n' / 3^a'):
u^(N'/l^e) = 1 read as V_(N'/l^e)(6n) = 2 mod q', N' = q' - eps'; the edge: V_(2 * 3^(a'+1))(6n) = 2.
The tower points m_k = T^k(6n)/6 (k = 1, 2) are checked against the progression."""
from sympy import isprime, jacobi_symbol, factorint

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def lucV(P, m, q):
    a, b = 2 % q, P % q
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


def v3(m):
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v


def T(x):
    return x ** 3 - 3 * x


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
TMAX = 3000

# P3: the tower on the progression
tow_exc = 0
for n in bases:
    AB = 9 * n * n - 1
    y = 6 * n
    for k in (1, 2):
        y = T(y)
        if y % 6 or (y // 6 - n) % (2 * AB):
            tow_exc += 1
say(f"P3: tower points m_1, m_2 at {len(bases)} bases: off the progression at {tow_exc}")
say(f"P3: T(6)/6 = {T(6) // 6}; (33 - 1) / (2 * 8) = {(33 - 1) / 16}")

half_exc = blk_exc = step_exc = split_exc = 0
odd_t_gears = even_t_gears = odd_n_gears = 0
twins = 0
edges = []
tower_hits = []
part = {}  # l -> [holds, total] for e = 1
for n in bases:
    AB = 9 * n * n - 1
    R, L = 6 * n + 2, 6 * n - 2
    towers = set()
    y = 6 * n
    for k in range(1, 3):
        y = T(y)
        towers.add((y // 6 - n) // (2 * AB))
    for t in range(1, TMAX + 1):
        n2 = n + 2 * AB * t
        if not (isprime(6 * n2 - 1) and isprime(6 * n2 + 1)):
            continue
        twins += 1
        a2 = v3(n2)
        r2 = n2 // 3 ** a2
        fac = factorint(r2)
        for e in (1, -1):
            q = 6 * n2 + e
            N = q - e
            if jacobi_symbol(AB, q) != e:
                half_exc += 1
            step = jacobi_symbol(R, q) == 1 and jacobi_symbol(L, q) == e
            edge = lucV(6 * n, 2 * 3 ** (a2 + 1), q) == 2
            parts = {l: lucV(6 * n, N // l ** ee, q) == 2 for l, ee in fac.items()}
            if edge != all(parts.values()):
                split_exc += 1
            if n % 2 == 1:
                odd_n_gears += 1
                if n2 % 2 == 0:
                    blk_exc += 1
            elif t % 2 == 1:
                odd_t_gears += 1
                if jacobi_symbol(R, q) != -1 or edge:
                    blk_exc += 1
            else:
                even_t_gears += 1
                if not step:
                    step_exc += 1
            for l, ee in fac.items():
                if l >= 5 and ee == 1 and t not in towers:
                    part.setdefault(l, [0, 0])
                    part[l][1] += 1
                    part[l][0] += parts[l]
            if edge:
                (tower_hits if t in towers else edges).append((n, t, n2, e, r2))
say(f"twin bases on the progressions: {twins}")
say(f"P2: half exceptions {half_exc}; gears with n odd {odd_n_gears}, n even t odd {odd_t_gears}, n even t even "
    f"{even_t_gears}; odd-t block / parity exceptions {blk_exc}; even-t first-step exceptions {step_exc}; "
    f"edge vs split exceptions {split_exc}")
rates = {l: (h, tot, round(h / tot, 4), round(1 / l, 4)) for l, (h, tot) in sorted(part.items()) if tot >= 30}
say(f"P4: l-part (l exactly once in r', off the tower): l: (holds, total, rate, 1/l) for totals >= 30: {rates}")
say(f"P4: all l with any total: { {l: tuple(v) for l, v in sorted(part.items())} }")
say(f"P5: edges at tower points (t <= {TMAX}): {tower_hits}")
say(f"P5: edges off the tower: {len(edges)} {edges}")
with open("session112_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
