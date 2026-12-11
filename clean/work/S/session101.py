"""Session 101 checks: the hand-down along an arrow (K62). For a row p of the base n at level k (split
-N_k = p* (1 - 6t) on side N, N'_k = p* (1 - 6t) on side N'), every prime r of the mirror slot p* - 2 reads the gate
status of n from the handed-down trace Z = 12t - 1 (side N) or 1 - 12t (side N'). Also the T0 instance (no
congruence tie between unrelated members)."""
from sympy import factorint, isprime, jacobi_symbol

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def v3(k):
    e = 0
    while k % 3 == 0:
        k //= 3
        e += 1
    return e


def lucV(a, m, r):
    v0, v1 = 2 % r, a % r
    for bit in bin(m)[2:]:
        if bit == "1":
            v0, v1 = (v0 * v1 - a) % r, (v1 * v1 - 2) % r
        else:
            v0, v1 = (v0 * v0 - 2) % r, (v0 * v1 - a) % r
    return v0


FAC = {}


def order(a, r):
    eps = jacobi_symbol((a * a - 4) % r, r)
    if eps == 0:
        return None
    e = r - eps
    if e not in FAC:
        FAC[e] = factorint(e)
    m = e
    for f in FAC[e]:
        while m % f == 0 and lucV(a, m // f, r) == 2 % r:
            m //= f
    return m


def level_row(a, r):
    """(level, side) with level >= 0 if r divides N_level ('N') or N'_level ("N'"), else None."""
    o = order(a % r, r)
    if o is None:
        return None
    s = "N'"
    if o % 2 == 0:
        o //= 2
        s = "N"
    j = v3(o)
    if o != 3 ** j or j < 1:
        return None
    return (j - 1, s)


def predicted(Z, k, r, e_r):
    """Gate status of n at r read from the handed-down trace Z alone (K62 hand_gate, hand_low)."""
    if (Z + 2) % r == 0:
        return ("<k", "N")
    if (Z - 2) % r == 0:
        return ("<k", "N'")
    z = Z % r
    for j in range(e_r + 2):
        if (z - 1) % r == 0:
            return (k + j, "N")
        if (z + 1) % r == 0:
            return (k + j, "N'")
        z = T(z) % r
    return None


def twin_member(r):
    return (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2))


twins = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
arrows = exc = hits = 0
hit_rows = []
hit_rows_t = []
BRK = {}
T0N = 0
same_pair = 0
low_hits = 0
for n in twins:
    X = 6 * n
    for k in (1, 2):
        if k == 2 and n > 40:
            continue
        Y = X
        for _ in range(k):
            Y = T(Y)
        for side, V in (("N", -(Y - 1)), ("N'", Y + 1)):
            for p in factorint(abs(V)):
                if p < 5:
                    continue
                ps = p if p % 6 == 1 else -p
                c = V // ps
                assert (1 - c) % 6 == 0
                t = (1 - c) // 6
                Z = 12 * t - 1 if side == "N" else 1 - 12 * t
                slot = ps - 2
                for r in factorint(abs(slot)):
                    if r < 5 or (X * X - 4) % r == 0 or (X * X - 1) % r == 0:
                        continue
                    arrows += 1
                    T0N += t == 0
                    actual = level_row(X, r)
                    pred = predicted(Z, k, r, v3(r * r - 1))
                    if actual is None or actual[0] == 0:
                        ok = pred is None or pred == ("<k", "N") and False
                        ok = pred is None
                    elif actual[0] < k:
                        ok = pred == ("<k", actual[1])
                    else:
                        ok = pred == actual
                    if not ok:
                        exc += 1
                        if exc <= 5:
                            say(f"   exception: n={n} k={k} side={side} p={p} t={t} r={r} actual={actual} pred={pred}")
                    if actual is not None and actual[0] >= 1:
                        kind = ("t=0" if t == 0 else "t!=0", actual[0] - k if actual[0] >= k else "<k",
                                "same side" if actual[1] == side else "opposite side")
                        BRK[kind] = BRK.get(kind, 0) + 1
                        if t != 0 and r > X + 2 and twin_member(r) and abs(slot) != r:
                            hit_rows_t.append((n, k, side, p, t, r, actual))
                        hits += 1
                        low_hits += actual[0] < k
                        sp = abs(slot) == r
                        same_pair += sp
                        if r > X + 2 and twin_member(r) and not sp:
                            hit_rows.append((n, k, side, p, r, actual))
say(f"C1: twin bases n <= 300 (k = 1), n <= 40 (k = 2); arrows p -> r (r prime >= 5 of p* - 2, r not dividing "
    f"X^2 - 4 or X^2 - 1): {arrows}; status read from the handed-down trace differs from the order: {exc}")
say(f"C2: arrows whose r is a row of n (level >= 1): {hits} ({100.0 * hits / max(arrows, 1):.2f}%); of them read "
    f"through the levels below k: {low_hits}; r the mirror slot itself (same twin pair): {same_pair}")
say(f"C2: hits at a twin member above R in a different pair: {len(hit_rows)}; first ones (n, k, side, p, r, status): "
    f"{hit_rows[:10]}")

say(f"C2: arrows from a row that is the whole level number (t = 0, mirror slot = the other leg): {T0N}")
say(f"C2: hits by (t, level - k, side relative to p): {sorted(BRK.items(), key=str)}")
say(f"C2: hits with t != 0 at a twin member above R in a different pair: {len(hit_rows_t)}: {hit_rows_t[:10]}")

# T0 instance: two twin members above R (3 | M) and two twin bases with crossed outcomes
mem = []
for M in range(3, 400, 3):
    if isprime(6 * M - 1) and isprime(6 * M + 1):
        mem += [6 * M - 1, 6 * M + 1]
found = None
tb = [n for n in range(1, 61) if isprime(6 * n - 1) and isprime(6 * n + 1)]
for i, q in enumerate(mem):
    for q2 in mem[i + 1:]:
        passes = {}
        for n in tb:
            X = 6 * n
            if X + 2 >= q:
                continue
            a = lucV(X, 2 * 3 ** v3(q * q - 1), q) == 2
            b = lucV(X, 2 * 3 ** v3(q2 * q2 - 1), q2) == 2
            passes.setdefault((a, b), n)
        if (True, False) in passes and (False, True) in passes:
            found = (q, q2, passes[(True, False)], passes[(False, True)])
            break
    if found:
        break
say(f"C3: crossed outcomes (q, q', base passing at q only, base passing at q' only): {found}")

with open("session101_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
