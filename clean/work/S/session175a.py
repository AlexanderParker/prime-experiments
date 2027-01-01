"""Session 175, line S: checks for the goal tests of the class door.

Part A: the towers (record point 2; K58, K89 window_tower, K111 band_tower).
Part B: the window twins of level >= v below F_v^2 (record point 3), against the record's generic estimate E_v.
Part C: the class lemma (record point 3): class control at Q forces Q | u.

Bounded: levels 1..6, X <= 3000, gears < 2000, Q <= 120. No search, no full-period scan.
Factorizations are complete up to 10^16; members above that are left out and counted.
"""
import math
from sympy import factorint, isprime, primerange


def T(x):
    return x ** 3 - 3 * x


def Tk(x, k):
    for _ in range(k):
        x = T(x)
    return x


def v3(n):
    n = abs(n)
    c = 0
    while n % 3 == 0:
        n //= 3
        c += 1
    return c


def N(j):
    return 6 * 3 ** j


def F(j):
    return N(j) - 1


def in_class(p, Q):
    return p % Q in (1, Q - 1)


print("=" * 100)
print("PART A. The towers")
print("=" * 100)

# A1. the level of the column T^k(X)/6
bad = 0
tot = 0
for X in range(-300, 301, 3):
    if abs(X) < 3:
        continue
    for k in range(1, 5):
        Y = Tk(X, k)
        tot += 1
        if Y % 6 != 0 or v3(Y // 6) != v3(X) + k - 1:
            bad += 1
print(f"A1. T^k(X) in 6Z and v_3(T^k(X)/6) = v_3(X) + k - 1: X in 3Z, 3 <= |X| <= 300, k = 1..4: "
      f"{tot} cases, {bad} exceptions")

# A2. class plus size: |T^k(X)| + 1 < F_k^2
print("\nA2. class plus size, |T^k(X)| + 1 < F_k^2, X in 3Z, 3 <= X <= 3000 (K89 window_tower decides it)")
print(f"{'k':>2} {'F_k':>6} {'F_k^2':>10} {'|T^k(3)|':>40} {'digits':>6} {'X with the bound':>20}")
for k in range(1, 5):
    hits = [X for X in range(3, 3001, 3) if abs(Tk(X, k)) + 1 < F(k) ** 2]
    t3 = Tk(3, k)
    s = str(t3) if len(str(t3)) <= 40 else str(t3)[:20] + "..."
    print(f"{k:>2} {F(k):>6} {F(k) ** 2:>10} {s:>40} {len(str(abs(t3))):>6} {str(hits):>20}")
for X in (3, 6):
    Y = T(X)
    print(f"   T({X}) = {Y}: members {Y - 1}, {Y + 1}, both prime: {isprime(Y - 1) and isprime(Y + 1)}")
print("   band (K111 band_tower), |T^k(X)| + 1 < F_k^3:")
for k in range(1, 5):
    hits = [X for X in range(3, 3001, 3) if abs(Tk(X, k)) + 1 < F(k) ** 3]
    print(f"   k = {k}: X = {hits}")

# A3. the class of every prime divisor of T^k(X) -+ 1 (K58), factored completely up to 10^16
print("\nA3. every prime divisor of T^k(X) -+ 1 is +-1 mod N_k = 2 * 3^(k+1) (K58 order_law_N, order_law_N')")
CAP = 10 ** 16
checked = 0
primes_seen = 0
exc = 0
left_out = 0
plan = [(1, range(3, 301, 3)), (2, range(3, 61, 3)), (3, range(3, 7, 3)), (4, range(3, 4, 3))]
for k, xs in plan:
    Q = 2 * 3 ** (k + 1)
    for X in xs:
        Y = Tk(X, k)
        for m in (Y - 1, Y + 1):
            if abs(m) > CAP:
                left_out += 1
                continue
            checked += 1
            for p in factorint(abs(m)):
                primes_seen += 1
                if not in_class(p, Q):
                    exc += 1
print(f"   members factored completely: {checked}; prime divisors: {primes_seen}; outside the class: {exc}")
print(f"   members above 10^16 left out (not factored): {left_out}")
print(f"   T^2(3) - 1 = 5777 = {factorint(5777)}, T^2(3) + 1 = 5779 = {factorint(5779)}")

# A4. the number of X mod p at which p divides T^k(X) -+ 1
print("\nA4. roots of T^k(X) = +-1 mod p, primes 5 <= p < 2000, k = 1..4")
print(f"{'k':>2} {'class primes':>12} {'roots per class prime (minus, plus)':>36} {'non-class primes with a root':>28}")
for k in range(1, 5):
    Q = 2 * 3 ** (k + 1)
    rset = set()
    nonc = 0
    ncl = 0
    for p in primerange(5, 2000):
        rm = rp = 0
        for X in range(p):
            y = X
            for _ in range(k):
                y = (y * y * y - 3 * y) % p
            if y == 1:
                rm += 1
            elif y == p - 1:
                rp += 1
        if in_class(p, Q):
            ncl += 1
            rset.add((rm, rp))
        elif rm or rp:
            nonc += 1
    print(f"{k:>2} {ncl:>12} {str(sorted(rset)):>36} {nonc:>28}")

# A5. the class strike mass on a tower member (HEURISTIC model: each class prime p strikes a member with
# probability 3^k/p, A4)
print("\nA5. class strike mass sum 3^k/p over class primes N_k - 1 <= p <= B, against ln(ln B / ln(N_k - 1))")
print(f"{'k':>2} {'B':>10} {'mass':>8} {'ln(lnB/lnF_k)':>14}")
plist = list(primerange(5, 10 ** 6))
for k in range(1, 5):
    Q = 2 * 3 ** (k + 1)
    for B in (10 ** 4, 10 ** 5, 10 ** 6):
        mass = sum(3 ** k / p for p in plist if p <= B and p >= F(k) and in_class(p, Q))
        print(f"{k:>2} {B:>10} {mass:>8.3f} {math.log(math.log(B) / math.log(F(k))):>14.3f}")
print("\n   Predicted mass on the tower member T^k(3) (formula ln(ln sqrt M / ln F_k)); P(member prime) ~ lnF_k/ln sqrtM")
print(f"{'k':>2} {'digits of T^k(3)':>16} {'mass':>8} {'P(both prime) ~':>16} {'partial sum':>12}")
s = 0.0
for k in range(1, 11):
    # log10 of T^k(3): T^k(3) ~ lambda^(3^k) with lambda + 1/lambda = 3
    lam = (3 + math.sqrt(5)) / 2
    lnM = 3 ** k * math.log(lam)
    mass = math.log((lnM / 2) / math.log(F(k)))
    pb = (math.log(F(k)) / (lnM / 2)) ** 2
    s += pb
    print(f"{k:>2} {lnM / math.log(10):>16.1f} {mass:>8.3f} {pb:>16.3e} {s:>12.4f}")

print()
print("=" * 100)
print("PART B. Window twins of level >= v below F_v^2 (columns y >= 1)")
print("=" * 100)
E = {1: "21.9", 2: "1870", 3: "4.65e5", 4: "1.22", 5: "4e-56", 6: "(below 4e-56)"}
print(f"{'v':>2} {'F_v':>6} {'F_v^2':>10} {'columns':>8} {'window twins':>12} {'E_v (record, S166 WGT)':>24}")
for v in range(1, 7):
    step = 3 ** v
    lim = F(v) ** 2
    cols = 0
    tw = []
    y = step
    while 6 * y + 1 < lim:
        cols += 1
        if isprime(6 * y - 1) and isprime(6 * y + 1):
            tw.append(y)
        y += step
    print(f"{v:>2} {F(v):>6} {lim:>10} {cols:>8} {len(tw):>12} {E[v]:>24}")
    if len(tw) <= 14:
        print(f"    y = {tw}")

print()
print("=" * 100)
print("PART C. The class lemma: both members class-controlled at Q => Q | u")
print("=" * 100)
QMAX = 120
LIM = QMAX * QMAX + 2
spf = list(range(LIM + 1))
for i in range(2, int(LIM ** 0.5) + 1):
    if spf[i] == i:
        for m in range(i * i, LIM + 1, i):
            if spf[m] == m:
                spf[m] = i


def pf(n):
    s = set()
    while n > 1:
        p = spf[n]
        s.add(p)
        while n % p == 0:
            n //= p
    return s


def controlled(n, Q):
    return all(in_class(p, Q) for p in pf(n))


for qmax in (60, QMAX):
    cases = exc = cert = cert_bad = 0
    for Q in range(5, qmax + 1):
        for u in range(2, Q * Q):
            if controlled(u - 1, Q) and controlled(u + 1, Q):
                cases += 1
                if u % Q != 0:
                    exc += 1
                if u + 1 < (Q - 1) ** 2:
                    cert += 1
                    if not ((u - 1 == 1 or isprime(u - 1)) and isprime(u + 1)):
                        cert_bad += 1
    print(f"Q = 5..{qmax}, 2 <= u < Q^2: {cases} cases with both members class-controlled; "
          f"{exc} with Q not dividing u; {cert} below (Q-1)^2, of which {cert_bad} not prime pairs")
print("\nThe cases at Q = 5..30 (u, u - 1, u + 1):")
for Q in range(5, 31):
    row = [u for u in range(2, Q * Q) if controlled(u - 1, Q) and controlled(u + 1, Q)]
    print(f"  Q = {Q:>3}: u = {row}")
