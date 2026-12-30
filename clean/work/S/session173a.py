# session173a.py -- the origin object on the ray y = 3^j w, levels 1..6 (bounded, no search beyond the gate)
# Parts: gate; run from the origin with strikers; gear offsets and the division map; residue origin run R_j(q);
# level step identity; level lift (K95 strike_class at all gears); goal-test numbers.
import math
from sympy import factorint, isprime, primerange, n_order

out = []
def P(s=""):
    out.append(s)

N = lambda j: 6 * 3 ** j

# ---- Part 1: gate: least twin column of level >= j, by direct scan of w on the ray
P("Part 1. Gate: w_j = least w >= 1 with N_j w - 1 and N_j w + 1 both prime, N_j = 6 * 3^j")
rec_t = {1: 3, 2: 18, 3: 135, 4: 1620, 5: 7047, 6: 23328}
wj = {}
for j in range(1, 7):
    w = 1
    while not (isprime(N(j) * w - 1) and isprime(N(j) * w + 1)):
        w += 1
    wj[j] = w
    P(f"  j={j}  w_j={w}  t_j=3^j w_j={3**j*w}  record t_j={rec_t[j]}  {'OK' if 3**j*w == rec_t[j] else 'DIFF'}")
assert all(3 ** j * wj[j] == rec_t[j] for j in wj)

# ---- Part 2: the run from the origin, every column, full factorization of both members
def fstr(n):
    f = factorint(n)
    return "*".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))

def offset(p, j):
    c = pow(N(j) % p, -1, p)          # left walk at w = c mod p, right walk at w = -c mod p
    return c, min(c, p - c)

P()
P("Part 2. The run from the origin: columns w = 1..w_j at level j; strikers = prime factors of a composite member")
P("  cols: j w | left member = factorization | right member = factorization | strikers (gear:leg) | n | least striker p, its offset o_p(j)")
sole = {}
sole_list = []
least_off_ok = 0
least_off_tot = 0
for j in range(1, 7):
    nsole = 0
    for w in range(1, wj[j] + 1):
        L, R = N(j) * w - 1, N(j) * w + 1
        st = []
        for leg, m in (("L", L), ("R", R)):
            if not isprime(m):
                for p in sorted(factorint(m)):
                    st.append((p, leg))
        real = sorted({p for p, g in st if p * p <= (L if g == "L" else R)})
        n = len(st)
        if st and len(real) == 1:
            nsole += 1
            sole_list.append((j, w, real[0]))
        if st:
            pmin = min(p for p, _ in st)
            c, o = offset(pmin, j)
            least_off_tot += 1
            if o <= w:
                least_off_ok += 1
            tail = f"{pmin}, o={o}"
        else:
            tail = "open (twin)"
        P(f"  {j} {w} | {L} = {fstr(L)} | {R} = {fstr(R)} | {' '.join(f'{p}:{g}' for p, g in st) or '-'} | {n} | {tail}")
    sole[j] = nsole
P("  (strikers list every prime factor of a composite member; a real striker is one with p^2 <= its member)")
P("  columns with exactly one real striker, per level: " + ", ".join(f"j={j}: {sole[j]} of {wj[j]-1}" for j in sole))
P("  those columns (j, w, gear): " + " ".join(f"({a},{b},{c})" for a, b, c in sole_list))
P(f"  least striker's offset o_p(j) <= w at {least_off_ok} of {least_off_tot} struck columns (every striker's walk passes w)")

# ---- Part 3: gear offsets and the division map c -> (c + k p) / 3
P()
P("Part 3. Offsets c_p(j) = (6 * 3^j)^-1 mod p (left walk c + pZ, right walk -c + pZ), j = 0..6, and o_p = min(c, p - c)")
gears = list(primerange(5, 48))
P("  p | ord_p(9) | c_p(0..6) | o_p(0..6)")
bad_div = 0
bad_bez = 0
for p in gears:
    cs = [offset(p, j)[0] for j in range(7)]
    os_ = [offset(p, j)[1] for j in range(7)]
    for j in range(6):
        c = cs[j]
        k = (-c * pow(p, -1, 3)) % 3
        if (c + k * p) % 3 != 0 or (c + k * p) // 3 != cs[j + 1]:
            bad_div += 1
    for j in range(7):
        m = (-pow(p, -1, N(j))) % N(j)
        if (1 + m * p) % N(j) != 0 or (1 + m * p) // N(j) != cs[j]:
            bad_bez += 1
    P(f"  {p} | {n_order(9, p)} | {cs} | {os_}")
P(f"  division map c_p(j+1) = (c_p(j) + k p)/3, k = -c p^-1 mod 3: exceptions {bad_div} of {len(gears)*6}")
P(f"  Bezout form c_p(j) = (1 + m p)/N_j, m = -p^-1 mod N_j: exceptions {bad_bez} of {len(gears)*7}")

# ---- Part 4: residue origin run R_j(q): least w >= 1 with N_j w -+ 1 prime to every gear 5..q
P()
P("Part 4. R_j(q) = least w >= 1 open to the gears 5..q on the level-j ray (origin phasing); * = certified (6*3^j*R + 1 <= q^2)")
qs = list(primerange(5, 98))
P("  q | " + " | ".join(f"j={j}" for j in range(1, 7)))
first_cert = {}
cert_agree = 0
cert_tot = 0
cert_twin = 0
for q in qs:
    g = list(primerange(5, q + 1))
    row = []
    for j in range(1, 7):
        w = 1
        while any((N(j) * w - 1) % p == 0 or (N(j) * w + 1) % p == 0 for p in g):
            w += 1
        cert = N(j) * w + 1 <= q * q
        if cert:
            cert_tot += 1
            if isprime(N(j) * w - 1) and isprime(N(j) * w + 1) and N(j) * w - 1 > q:
                cert_twin += 1
            if w == wj[j]:
                cert_agree += 1
            first_cert.setdefault(j, q)
        row.append(f"{w}{'*' if cert else ''}")
    P(f"  {q} | " + " | ".join(row))
P(f"  certified entries equal to w_j: {cert_agree} of {cert_tot}; the others are later twin columns (w_j's members are gears <= q)")
P(f"  certified entries that are twin columns with both members > q: {cert_twin} of {cert_tot}")
P("  least certifying q per level: " + ", ".join(f"j={j}: {first_cert.get(j)}" for j in range(1, 7)))
P("  sqrt(6 t_j + 1) per level: " + ", ".join(f"j={j}: {math.sqrt(6*rec_t[j]+1):.1f}" for j in range(1, 7)))

# ---- Part 5: level step identity: column w of level j+1 is column 3w of level j (struck sets at range 97, |w| <= 300)
P()
g97 = list(primerange(5, 98))
def struck(j, w, g):
    return any((N(j) * w - 1) % p == 0 or (N(j) * w + 1) % p == 0 for p in g)
bad = 0
tot = 0
for j in range(0, 6):
    for w in range(-300, 301):
        tot += 1
        if struck(j + 1, w, g97) != struck(j, 3 * w, g97):
            bad += 1
P(f"Part 5. Level step S_(j+1) = (S_j cap 3Z)/3 at range 97, j = 0..5, |w| <= 300: exceptions {bad} of {tot}")
bad = 0
tot = 0
for j in range(0, 7):
    for w in range(-300, 301):
        tot += 1
        if struck(j, w, g97) != struck(j, -w, g97):
            bad += 1
P(f"  mirror S_j = -S_j at range 97, j = 0..6, |w| <= 300: exceptions {bad} of {tot}; origin w = 0 struck at no level: "
  f"{not any(struck(j, 0, g97) for j in range(7))}")

# ---- Part 6: the level lift: gear p strikes (j, w) iff it strikes (j + k, w) when ord_p(9) | k (K95 strike_class)
P()
P("Part 6. Level lift u -> 3^k u: a symmetry of gear p's strikes iff p | 9^k - 1 (levels j, j + k <= 6, |w| <= 300)")
P("  k | prime factors of 9^k - 1 (gears >= 5) | exceptions of the lift at those gears | gears 5..47 not dividing 9^k - 1 whose strikes move")
for k in range(1, 7):
    gk = [p for p in factorint(9 ** k - 1) if p >= 5]
    bad = 0
    tot = 0
    for p in gk:
        for j in range(0, 7 - k):
            for w in range(-300, 301):
                tot += 1
                if struck(j, w, [p]) != struck(j + k, w, [p]):
                    bad += 1
    moved = [p for p in gears if p not in gk and any(struck(0, w, [p]) != struck(k, w, [p]) for w in range(0, p))]
    P(f"  {k} | {gk} | {bad} of {tot} | {len(moved)} of {len([p for p in gears if p not in gk])}")

# ---- Part 7: goal-test numbers
P()
P("Part 7. Goal-test numbers")
P("  7a. L_q = lcm of ord_p(9), p = 5..q; delta_q = prod (1 - 2/p); ORB heuristic max ln(L_q)/delta_q; log_3 of q^2/6")
L = 1
d = 1.0
for q in primerange(5, 30):
    L = L * n_order(9, q) // math.gcd(L, n_order(9, q))
    d *= 1 - 2 / q
    maxR6 = 0
    g = list(primerange(5, q + 1))
    for j in range(1, 7):
        w = 1
        while struck(j, w, g):
            w += 1
        maxR6 = max(maxR6, w)
    P(f"  q={q}  L_q={L}  delta_q={d:.4f}  ln(L_q)/delta_q={math.log(L)/d:.1f}  max R_j(q) over j=1..6: {maxR6}  q^2={q*q}  "
      f"lift 3^L_q > q^2: {L * math.log(3) > 2 * math.log(q)}")
P("  (ORB's maximum over all L_q levels is not computed: levels above 6 are outside this session's bound; "
  "for q = 29 that leaves 27714 of 27720 level classes)")
S = 4 * (9 / 4) * (0.6601618158468696 / 0.75)
P(f"  7b. singular series S = {S:.3f}")
def Ej(j, B):
    a = N(j)
    return S * sum(1 / (math.log(a * w - 1) * math.log(a * w + 1)) for w in range(1, B + 1))
tot = 0.0
P("  ORL: probability heuristic exp(-E_j(j^3)) that the first twin column of level >= j lies beyond w = j^3")
for j in range(1, 31):
    e = Ej(j, j ** 3)
    pr = math.exp(-e)
    tot += pr
    if j <= 12 or j % 6 == 0:
        P(f"    j={j}  E_j(j^3)={e:.2f}  exp(-E)={pr:.3e}  running sum={tot:.4f}")
P(f"  ORL sum over j = 1..30: {tot:.4f}")
part = 0.0
P("  Fixed column w = 1 across levels (C26): expected twin count sum_j S/(ln(N_j - 1) ln(N_j + 1))")
for j in range(1, 201):
    part += S / (math.log(N(j) - 1) * math.log(N(j) + 1))
    if j in (1, 2, 5, 10, 20, 50, 100, 200):
        P(f"    through j={j}: {part:.4f}")
P("  tail after j = 200 is below S/(ln 3)^2 / 200 = " + f"{S/(math.log(3)**2)/200:.4f}")
P("  7c. Home's images: column w = M_z = prod of gears 5..z at level 1 (open to those gears by construction)")
M = 1
for z in primerange(5, 30):
    M *= z
    P(f"    z={z}  M={M}  member 18 M + 1 = {18*M+1}  z^2 = {z*z}  certified by the gears <= z: {18*M+1 <= z*z}")

open(r"C:\dev\clean\work\S\session173a_out.txt", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out[:12]))
print("lines:", len(out))