"""Session 87 checks (seconds): the mirror family on one leg, the carry as a mirror move, the moved mirror,
two rows and the ladder.  Every check compares two sets or two maps; a count appears only as the size of a
set that must equal another."""
from math import prod

def primes(a, b):
    return [p for p in range(max(a, 2), b + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]

def x(j):            # the leg line: column j holds 6j - 1
    return 6 * j - 1

def star(p):         # the signed row, = 1 mod 6
    return p if p % 6 == 1 else -p

def kcol(p):         # row p's own column: x(k_p) = -p*
    return -(star(p) - 1) // 6

def mirror(s, j):    # M_s on columns
    return -j - s

def opn(n, rows):
    return all(n % r for r in rows)

def aligned(s, j, rows):
    return opn(x(j), rows) and opn(x(mirror(s, j)), rows)

def carry(u, j):     # the carry by the multiplier u (u = 1 mod 6) on columns: x -> u x
    return (1 - u) // 6 + u * j

def s_of(t):         # 3s + 1 = t
    assert (t - 1) % 3 == 0
    return (t - 1) // 3

bad = {}
def check(name, ok):
    bad[name] = bad.get(name, 0) + (0 if ok else 1)

# C1. Strike rule under M_s: teeth of row r, one tooth iff r | 3s+1, mirror tooth at own - (s + h_r) mod r.
cells = 0
for r in primes(5, 43):
    h = pow(3, -1, r); a = pow(6, -1, r)
    for s in range(-80, 81):
        teeth = {j for j in range(r) if x(j) % r == 0 or x(mirror(s, j)) % r == 0}
        b = (a - (s + h)) % r
        check("C1 teeth", teeth == {a, b})
        check("C1 one tooth", (len(teeth) == 1) == ((3 * s + 1) % r == 0))
        cells += 1
print(f"C1 strike rule: {cells} cells, exceptions {bad['C1 teeth']} (classes), {bad['C1 one tooth']} (one tooth)")

# C2. M_s keeps the leg's open set of the machine 5..q iff P | 3s+1 (one period of columns).
for q in (7, 11, 13):
    rows = primes(5, q); P = prod(rows)
    keep = [s for s in range(-3 * P, 3 * P + 1)
            if all(opn(x(j), rows) == opn(x(mirror(s, j)), rows) for j in range(P))]
    pred = [s for s in range(-3 * P, 3 * P + 1) if (3 * s + 1) % P == 0]
    check("C2", keep == pred)
    print(f"C2 machine 5..{q}: P = {P}; keeping s: {keep}; predicted {pred}")

# C3. The centre of M_s is an alignment at every cut iff s = 0: list s in -300..300 whose centre numbers have no
#     prime factor >= 5 (s even: the number -t; s odd: the pair -t-3, -t+3).
def no_row(n):
    n = abs(n)
    for d in (2, 3):
        while n % d == 0 and n > 1:
            n //= d
    return n == 1
cen = []
for s in range(-300, 301):
    t = 3 * s + 1
    nums = [-t] if s % 2 == 0 else [-t - 3, -t + 3]
    if s % 2 == 0:
        check("C3 centre column", x(-s // 2) == -t)
    else:
        check("C3 centre pair", x(-(s + 1) // 2) == -t - 3 and x(-(s - 1) // 2) == -t + 3)
    if all(no_row(m) for m in nums):
        cen.append(s)
print(f"C3 centre: s in -300..300 with centre open at every cut: {cen}; exceptions {bad.get('C3 centre column',0)+bad.get('C3 centre pair',0)}")

# C4. The carry conjugates the mirrors: carry_p(M_s j) = M_s'(carry_p j), 3s'+1 = p*(3s+1);
#     two carries compose to the carry by the product and commute.
cells = 0
for p in primes(5, 61):
    u = star(p)
    for s in range(-50, 51):
        s2 = s_of(u * (3 * s + 1))
        for j in range(-100, 101):
            check("C4 conj", carry(u, mirror(s, j)) == mirror(s2, carry(u, j))); cells += 1
for p in primes(5, 43):
    for p2 in primes(5, 43):
        u, v = star(p), star(p2)
        for j in range(-60, 61):
            check("C4 comp", carry(v, carry(u, j)) == carry(u * v, j) == carry(u, carry(v, j)))
print(f"C4 carry against mirror: {cells} cells, exceptions {bad['C4 conj']}; composition exceptions {bad['C4 comp']}")

# C5. At a cut c < p the carry maps the alignments about M_s one to one onto the alignments about M_s' on p's comb.
for c, p, s, J in [(19, 23, 0, 400), (19, 31, 0, 400), (31, 37, 0, 600), (31, 97, 0, 600),
                   (19, 23, 1, 400), (19, 29, -3, 400), (31, 41, 5, 600), (31, 43, -7, 600)]:
    rows = primes(5, c); u = star(p); s2 = s_of(u * (3 * s + 1))
    A = {carry(u, j) for j in range(-J, J + 1) if aligned(s, j, rows)}
    lo, hi = sorted((carry(u, -J), carry(u, J)))
    B = {j for j in range(lo, hi + 1) if x(j) % p == 0 and aligned(s2, j, rows)}
    allB = sum(1 for j in range(lo, hi + 1) if aligned(s2, j, rows))
    check("C5", A == B)
    print(f"C5 cut {c}, row {p}, s = {s} -> s' = {s2}: carried {len(A)}, on the comb {len(B)}, equal {A == B}; "
          f"all alignments about M_s' in the carried range {allB}")

# C6. Row p replays the leg line from its own column: tooth k_p + p* m holds p* x(m); M_(s_p) pairs tooth m with -m.
cells = 0
for p in primes(5, 97):
    u, k = star(p), kcol(p); sp = s_of(u)
    check("C6 centre", -sp == 2 * k and x(k) == -u)
    for m in range(-50, 51):
        j = k + u * m
        check("C6 tooth", x(j) == u * x(m) and x(j) % p == 0)
        check("C6 mirror", mirror(sp, j) == k - u * m); cells += 1
print(f"C6 own column and teeth: rows 5..97, m in -50..50, {cells} cells, exceptions "
      f"{bad['C6 centre'] + bad['C6 tooth'] + bad['C6 mirror']}")

# C7. The moved mirror M_(s_p): pairs (x, -x - 2p*). Between home and its image the two numbers have the same sign and
#     |x| + |y| = 2p; outside, opposite signs and ||x| - |y|| = 2p.  Off the comb: no row divides both numbers.
cells = 0
for p in primes(5, 97):
    u = star(p); sp = s_of(u)
    lo, hi = sorted((0, -sp))
    check("C7 home image", x(mirror(sp, 0)) == (2 * p + 1 if p % 6 == 5 else -(2 * p - 1)))
    for j in range(-400, 401):
        a, b = x(j), x(mirror(sp, j))
        same = a * b > 0
        if (lo <= j <= hi) != same and "C7 first" not in bad:
            bad["C7 first"] = 0
            print(f"   pre-registered 'same sign between home and its image, ends included' fails first at row {p}, "
                  f"column {j}: pair ({a}, {b})")
        bad["C7 pre-registered ends"] = bad.get("C7 pre-registered ends", 0) + ((lo <= j <= hi) != same)
        sumside = (-sp <= j <= 0) if u > 0 else (0 < j < -sp)       # corrected statement
        check("C7 corrected", sumside == same)
        if same:
            check("C7 sum", abs(a) + abs(b) == 2 * p)
        else:
            check("C7 difference", abs(abs(a) - abs(b)) == 2 * p)
        common = [r for r in primes(5, 200) if a % r == 0 and b % r == 0]
        check("C7 common", common == ([p] if a % p == 0 else []))
        cells += 1
print(f"C7 the moved mirror: rows 5..97, columns -400..400, {cells} cells; pre-registered ends: "
      f"{bad['C7 pre-registered ends']} exceptions; corrected statement: "
      f"{bad['C7 corrected'] + bad['C7 sum'] + bad['C7 difference'] + bad['C7 common'] + bad['C7 home image']} exceptions")
c, p = 31, 97
rows = primes(5, c); sp = s_of(star(p))
st = [(x(j), x(mirror(sp, j))) for j in range(min(0, -sp), max(0, -sp) + 1)
      if aligned(sp, j, rows) and j <= mirror(sp, j)]
print(f"   cut 31, row 97, aligned pairs between home and its image: {st}")

# C8. Two rows: the alignments about M_t, t = p* p'*, at a cut below both rows, split into four disjoint parts:
#     carried by p p' from M_0, carried by p from the primitive part about p'*, carried by p' from the primitive part
#     about p*, and the primitive part about t (no row of t divides both numbers).
for c, p, p2, J in [(19, 23, 29, 3000), (13, 17, 19, 3000), (31, 37, 43, 4000)]:
    rows = primes(5, c); u, v = star(p), star(p2); t = u * v; s = s_of(t)
    lo, hi = -J, J
    A = {j for j in range(lo, hi + 1) if aligned(s, j, rows)}
    def prim(tt, j):
        a, b = x(j), x(mirror(s_of(tt), j))
        return not any(a % r == 0 and b % r == 0 for r in primes(5, max(abs(tt), 7)) if tt % r == 0)
    parts = {}
    parts["pp'"] = {j for j in A if x(j) % p == 0 and x(j) % p2 == 0}
    parts["p"] = {j for j in A if x(j) % p == 0 and x(j) % p2}
    parts["p'"] = {j for j in A if x(j) % p2 == 0 and x(j) % p}
    parts["prim"] = {j for j in A if x(j) % p and x(j) % p2}
    ok = True
    for j in parts["pp'"]:
        m = (j - (1 - t) // 6) // t
        ok &= carry(t, m) == j and aligned(0, m, rows)
    for j in parts["p"]:
        m = (j - (1 - u) // 6) // u
        ok &= carry(u, m) == j and aligned(s_of(v), m, rows) and x(m) % p2 != 0
    for j in parts["p'"]:
        m = (j - (1 - v) // 6) // v
        ok &= carry(v, m) == j and aligned(s_of(u), m, rows) and x(m) % p != 0
    for j in parts["prim"]:
        ok &= prim(t, j)
    check("C8", ok and sum(len(P_) for P_ in parts.values()) == len(A))
    print(f"C8 cut {c}, rows {p}, {p2}: t = {t}, s = {s}; alignments in columns -{J}..{J}: {len(A)} = "
          + " + ".join(f"{len(v_)} ({k_})" for k_, v_ in parts.items()) + f"; sources verified {ok}")

# C9. The top of the ladder: D = every row of the machine 5..q; taking row p out leaves the open columns minus the one
#     class x = -2t' mod p, t' = t_D / p*.  Adding p back restores them.
for q in (11, 13):
    rows = primes(5, q); P = prod(rows); tD = prod(star(r) for r in rows)
    for p in rows:
        t1 = tD // star(p); s1 = s_of(t1)
        A = {j for j in range(P) if aligned(s1, j, rows)}
        pred = {j for j in range(P) if opn(x(j), rows) and (x(j) + 2 * t1) % p}
        full = {j for j in range(P) if aligned(s_of(tD), j, rows)}
        check("C9", A == pred and full == {j for j in range(P) if opn(x(j), rows)})
    print(f"C9 machine 5..{q}: t_D = {tD}; removal rule for each row, exceptions {bad.get('C9', 0)}")

# C10. Which alignment sets the leg's own symmetries (translations by P, mirrors M_u with P | 3u+1) carry onto A_1:
#      predicted exactly t = +1 or -1 mod P (t = 1 mod 3).  Machine 5..11, |t| < 3000.
rows = primes(5, 11); P = prod(rows)
A1 = frozenset(j for j in range(P) if aligned(0, j, rows))
u0 = next(u for u in range(P) if (3 * u + 1) % P == 0)
A1m = frozenset(mirror(u0, j) % P for j in A1)
found = []; pred = []
for t in range(-2999, 3000):
    if (t - 1) % 3:
        continue
    At = frozenset(j for j in range(P) if aligned(s_of(t), j, rows))
    if At == A1 or At == A1m:
        found.append(t)
    if t % P in (1, P - 1):
        pred.append(t)
check("C10", found == pred)
print(f"C10 machine 5..11: t with A_t = A_1 or its image under M_u: {len(found)} values, equal to the t = +-1 mod {P}: "
      f"{found == pred}; first ones {found[:8]}")

# C11. The leg line as a tree of least-row carries: every column n != 0 with |n| <= 3000 is the carry by the least row p
#      of x(n) of a column m whose number has no row below p (m = 0: n is row p's own column).
cells = 0
for n in range(-3000, 3001):
    if n == 0:
        continue
    N = abs(x(n)); p = next(d for d in range(5, N + 1) if N % d == 0)
    u = star(p); m = (n - (1 - u) // 6) // u
    ok = carry(u, m) == n and x(m) * u == x(n) and all(x(m) % r for r in primes(5, p - 1))
    ok &= (m == 0) == (N == p)
    check("C11", ok); cells += 1
print(f"C11 the carry tree: {cells} columns, exceptions {bad['C11']}")


# C12. (a) The translation by k_p (home to row p's own column) conjugates M_0 to M_(s_p) exactly, and carries the
#      alignments about M_0 onto those about M_(s_p) iff every row up to the cut divides k_p.  The offset form of 3.2:
#      the pair at offset d from k_p is (-p* + 6d, -p* - 6d), of the sum kind iff 6|d| < p.
for c in (5, 7, 13):
    rows = primes(5, c); P = prod(rows)
    for p in primes(7, 200):
        u = star(p); k = kcol(p); sp = s_of(u)
        check("C12 pairing", all(mirror(sp, j + k) == mirror(0, j) + k for j in range(-50, 51)))
        same = all(aligned(sp, j + k, rows) == aligned(0, j, rows) for j in range(P))
        if same != (k % P == 0) and "C12 first" not in bad:
            bad["C12 first"] = 0
            print(f"   pre-registered 'iff every row divides k_p' fails first at cut {c}, row {p} (p* = {u}, k_p = {k})")
        bad["C12 pre-registered"] = bad.get("C12 pre-registered", 0) + (same != (k % P == 0))
        check("C12 iff", same == all(u % r in (1, r - 1) for r in rows))   # corrected: p* = +-1 mod each row
        for d in range(-60, 61):
            a, b = x(k + d), x(mirror(sp, k + d))
            check("C12 offset", a == -u + 6 * d and b == -u - 6 * d and ((a * b > 0) == (6 * abs(d) < p)))
rows = primes(5, 5)
print(f"C12 translation and offsets: pre-registered iff: {bad['C12 pre-registered']} exceptions; corrected: "
      f"{bad['C12 pairing'] + bad['C12 iff'] + bad['C12 offset']} exceptions; "
      f"instance cut 5, row 7: column 0 aligned about M_2 {aligned(2, 0, rows)} (numbers {x(0)}, {x(-2)}), "
      f"column 0 - k_7 = 1 aligned about M_0 {aligned(0, 1, rows)} (numbers {x(1)}, {x(-1)})")

print("\nexceptions by check:", {k_: v for k_, v in bad.items() if k_ not in ("C7 first", "C7 pre-registered ends", "C12 first", "C12 pre-registered")})
