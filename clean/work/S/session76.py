"""Session 76: re-check of the level rule at k = 3 (X = T^3(3t), T(x) = x^3 - 3x), rows 5..3000, and of the
coprimality along T-orbits (levels 0..3 of X = 3t, t = 1..200, rows 5..3000)."""
P = [p for p in range(5, 3001) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
T = lambda x, p: (x * x * x - 3 * x) % p
bad = []
live = []
for p in P:
    L = R = 0
    for t in range(p):
        x = 3 * t % p
        for _ in range(3):
            x = T(x, p)
        L += (x - 1) % p == 0
        R += (x + 1) % p == 0
    exp = (27, 27) if p % 81 in (1, 80) else (0, 0)
    if (L, R) != exp:
        bad.append((p, L, R))
    if L:
        live.append(p)
print("k = 3: rows", len(P), "exceptions", bad[:5], len(bad), "live", live)
# orbit coprimality: a row dividing a number of level i divides no number of a level j > i
viol = 0
for t in range(1, 201):
    for p in P:
        x = 3 * t
        hit = []
        for lev in range(4):
            x = (x ** 3 - 3 * x) if lev else x
            xm = x % p
            if (xm - 1) % p == 0 or (xm + 1) % p == 0:
                hit.append(lev)
        if len(hit) > 1:
            viol += 1
print("orbit: (t, row) pairs with a row striking two levels:", viol)
