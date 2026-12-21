# Session 169, script a: the gate of the manager's points 4, 6 and 7.
# Run: uv run --no-project --with sympy --with numpy python session169a.py > session169a_out.txt
import sys
import numpy as np
import sympy as sp
from sympy import factorint, isprime

out = sys.stdout


def T(x):
    return x * x * x - 3 * x


def Tk(x, k):
    for _ in range(k):
        x = T(x)
    return x


def v3(n):
    n = abs(n)
    e = 0
    while n % 3 == 0 and n:
        n //= 3
        e += 1
    return e


def fac_str(n):
    f = factorint(abs(n))
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(f.items()))


def deep_at(m, L):
    """deep L m of K89: every prime factor q >= 5 and q = +-1 mod 3^(L+1)."""
    M = 3 ** (L + 1)
    for q in factorint(abs(m)):
        if q < 5 or (q % M not in (1, M - 1)):
            return False
    return abs(m) > 1


# ---------------------------------------------------------------- point 4
print("=" * 100)
print("1. Point 4: the integer form of LDF is the double tooth (K64/K108)")
print("=" * 100)
y, j, Tv = sp.symbols("y j T")
lhs1 = sp.expand((6 * y - 1) * (1 + (6 * y + 1) * j))
lhs2 = sp.expand((6 * y + 1) * (1 + (6 * y - 1) * j))
print("(6y - 1)(1 + (6y + 1) j) =", lhs1)
print("(6y + 1)(1 + (6y - 1) j) =", lhs2)
print("difference of the two right sides:", sp.expand(lhs2 - lhs1), "(= 2, the two legs differ by 2)")
print("first = 6y - 1 + (36y^2 - 1) j:", sp.expand(lhs1 - (6 * y - 1 + (36 * y * y - 1) * j)) == 0)
print("second = 6y + 1 + (36y^2 - 1) j:", sp.expand(lhs2 - (6 * y + 1 + (36 * y * y - 1) * j)) == 0)
print("So T - 1 and T + 1 take these forms with one j exactly when 36y^2 - 1 | T - 6y, j = (T - 6y)/(36y^2 - 1).")
print()


def roots_mod(p, L, target):
    """all x mod p with T^L(x) = target mod p (numpy, p < 2^24 here)."""
    x = np.arange(p, dtype=np.int64)
    z = x.copy()
    for _ in range(L):
        z2 = (z * z) % p
        z = (z2 * z - 3 * z) % p
    return np.nonzero(z == (target % p))[0]


def least_double_tooth_base(y, L):
    p, q = 6 * y - 1, 6 * y + 1
    rp = roots_mod(p, L, 1)
    rq = roots_mod(q, L, -1)
    m = p * q
    inv6 = pow(6, -1, m)
    # CRT: X = r mod p, X = s mod q
    ip = pow(p, -1, q)
    best = None
    for r in rp.tolist():
        for s in rq.tolist():
            X = (r + p * (((s - r) * ip) % q)) % m
            n = (X * inv6) % m
            if n == 0:
                n = m
            if best is None or n < best:
                best = n
    return best, len(rp), len(rq)


print("Least base n >= 1 with (36y^2 - 1) | T^L(6n) - 6y, and the two factorizations checked exactly:")
print(f"{'y':>9} {'L':>2} {'6y':>10} {'roots p':>7} {'roots q':>7} {'least n':>16}  check")
cases = [(18, 2, "manager"), (495, 2, "manager"), (747, 2, "manager"), (135, 3, "manager"),
         (3, 1, "own"), (21420, 2, "own"), (2165292, 4, "own")]
for yy, L, who in cases:
    n, a, b = least_double_tooth_base(yy, L)
    Y = Tk(6 * n, L)
    M2 = 36 * yy * yy - 1
    ok = (Y - 6 * yy) % M2 == 0
    jj = (Y - 6 * yy) // M2
    ok1 = Y - 1 == (6 * yy - 1) * (1 + (6 * yy + 1) * jj)
    ok2 = Y + 1 == (6 * yy + 1) * (1 + (6 * yy - 1) * jj)
    print(f"{yy:>9} {L:>2} {6*yy:>10} {a:>7} {b:>7} {n:>16}  divides={ok} left={ok1} right={ok2} ({who}; members "
          f"{'twin' if isprime(6*yy-1) and isprime(6*yy+1) else 'not twin'}; v_3(y) = {v3(yy)})")
print("Roots counted: T^L(x) = 1 mod p and T^L(x) = -1 mod q each have 3^L roots (BS law, S147).")
print()

# ---------------------------------------------------------------- point 6
print("=" * 100)
print("2. Point 6: depth at the own level read by K110 (prime_deep, deep_two)")
print("=" * 100)
cols = [(5778, "S168"), (2970, "S168"), (17442, "S168"), (128520, "S168"), (108, "S168"), (270, "S168"),
        (1998, "S168"), (1259388, "S168"), (3776868, "S168"), (12991752, "S168"), (1592622, "S168"),
        (4482, "manager"), (810, "manager"), (103842, "manager"), (3531600, "manager"), (32562, "manager"),
        (19030788, "manager"), (107353512, "manager"), (386370, "manager")]
print(f"{'6y':>10} {'L':>2} {'N_L':>5} {'F_L^3':>11} {'6y+1<F^3':>8}  member 6y-1 ; member 6y+1  -> reading   source")
ntw = ntooth = 0
for c, src in cols:
    L = v3(c // 6)
    N = 6 * 3 ** L
    F3 = (N - 1) ** 3
    reads = []
    kinds = []
    for m in (c - 1, c + 1):
        f = factorint(m)
        if isprime(m):
            cls = "+1" if m % N == 1 else ("-1" if m % N == N - 1 else "?")
            reads.append(f"{m} prime ({cls} mod N)")
            kinds.append("P")
        else:
            parts = []
            for qq, e in sorted(f.items()):
                r = qq % N
                k = (qq - 1) // N if r == 1 else ((qq + 1) // N if r == N - 1 else None)
                parts.append(f"{qq}" + (f"={k}N{'+1' if r == 1 else '-1'}" if k is not None else "(not +-1)"))
            reads.append(f"{m} = " + " * ".join(parts))
            kinds.append("T" if sum(f.values()) == 2 and all(qq % N in (1, N - 1) for qq in f) else "X")
    tw = kinds == ["P", "P"]
    ntw += tw
    ntooth += (not tw) and "X" not in kinds
    print(f"{c:>10} {L:>2} {N:>5} {F3:>11} {str(c+1<F3):>8}  {reads[0]} ; {reads[1]}  -> "
          f"{'twin' if tw else ('tooth' if 'X' not in kinds else 'NOT DEEP')}   {src}")
print(f"twin columns {ntw}, tooth columns {ntooth}, of {len(cols)} (the first 11 are the S168 list).")
print("Every prime member is +-1 mod N_L (the column's own level), so prime_deep makes it all-deep at L;")
print("every composite all-deep member is a product of two primes +-1 mod N_L (deep_two), as the table shows.")
print()

# ---------------------------------------------------------------- point 7
print("=" * 100)
print("3. Point 7: the whole cone A_1, in the coordinates of S150 (X = a + b th + c th^2, th^3 = 3 th - 1)")
print("=" * 100)
a, b, cc, t = sp.symbols("a b c t")
mth = t ** 3 - 3 * t + 1
Nm = sp.expand(sp.resultant(mth, a + (b - 1) * t + cc * t ** 2, t))
Np = sp.expand(sp.resultant(mth, a + (b + 1) * t + cc * t ** 2, t))
Q = -6 * a * b + 3 * a * cc - 3 * b ** 2 + 3 * cc ** 2
print("N(X - th) - N(X + th) - (2 - 2Q) =", sp.expand(Nm - Np - (2 - 2 * Q)))
col = sp.expand((Nm + Np) / 2)
print("column c(X) = (N(X - th) + N(X + th))/2 =", col)
print("on the cone Q = 0: N(X - th) = c + 1, N(X + th) = c - 1. The cone: a (2b - c) = c^2 - b^2.")
print("At X = a in Z: c = T(a) =", sp.expand(col.subs({b: 0, cc: 0})))
poly = sp.Poly(col, a, b, cc)
terms = [(int(coef), mon) for mon, coef in zip(poly.monoms(), poly.coeffs())]
assert all(sp.Integer(coef) == coef for coef, _ in terms)
print("monomials (coef, (deg a, deg b, deg c)):", terms)

R = 12000
LIM = 3_092_990_993 + 10  # F_5^3 = 1457^3 = 3092990993, with margin; the decade counts use < 10^7
found = {}  # |c| -> least box max(|b|, |c|)


def eval_col(A, B, C):
    with np.errstate(over="ignore"):
        tot = np.zeros(A.shape, dtype=np.int64)
        totf = np.zeros(A.shape, dtype=np.float64)
        for coef, (ea, eb, ec) in terms:
            term = np.full(A.shape, coef, dtype=np.int64)
            termf = np.full(A.shape, float(coef))
            for _ in range(ea):
                term = term * A
                termf = termf * A.astype(np.float64)
            for _ in range(eb):
                term = term * B
                termf = termf * B.astype(np.float64)
            for _ in range(ec):
                term = term * C
                termf = termf * C.astype(np.float64)
            tot = tot + term
            totf = totf + termf
    return tot, totf


cvec = np.arange(-R, R + 1, dtype=np.int64)
for bb in range(-R, R + 1):
    B = np.full(cvec.shape, bb, dtype=np.int64)
    den = 2 * bb - cvec
    num = cvec * cvec - bb * bb
    ok = den != 0
    dd = np.where(ok, den, 1)
    ok &= (num % dd) == 0
    if not ok.any():
        continue
    A = num[ok] // dd[ok]
    Cs = cvec[ok]
    Bs = B[ok]
    tot, totf = eval_col(A, Bs, Cs)
    sel = (np.abs(totf) < 1e12)
    if not sel.any():
        continue
    ex = tot[sel]
    box = np.maximum(np.abs(Bs[sel]), np.abs(Cs[sel]))
    keep = (np.abs(ex) < LIM) & (ex != 0) & (ex % 18 == 0)
    for val, bx in zip(np.abs(ex[keep]).tolist(), box[keep].tolist()):
        if val not in found or bx < found[val]:
            found[val] = bx
# the degenerate line 2b - c = 0 = c^2 - b^2, i.e. b = c = 0, X = a in Z (the integer tower)
for aa in range(-1500, 1501):
    val = abs(T(aa))
    if 0 < val < LIM and val % 18 == 0:
        found[val] = 0
print(f"cone columns with 18 | c, 0 < |c| < F_5^3 + 10, in the box max(|b|, |c|) <= {R} (with the line b = c = 0):",
      len(found))

# deep at 1 of both members, cached
cache = {}


def deep1(cv):
    if cv not in cache:
        cache[cv] = deep_at(cv - 1, 1) and deep_at(cv + 1, 1)
    return cache[cv]


print()
print("3a. Columns below C with both members all-deep at 1 (distinct |c|), by box R:")
boxes = [1500, 3000, 6000, 12000]
print(f"{'C':>10} " + " ".join(f"{'R=' + str(r):>9}" for r in boxes))
for C in [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7]:
    row = []
    for r in boxes:
        row.append(sum(1 for cv, bx in found.items() if cv < C and bx <= r and deep1(cv)))
    print(f"{C:>10} " + " ".join(f"{x:>9}" for x in row))
print("manager (R = 12000): 13, 43, 113, 292, 720; at 10^6: 279, 286, 290, 292; at 10^7: 667, 691, 710, 720.")
lst = sorted(cv for cv, bx in found.items() if cv < 1000 and deep1(cv))
print("the columns below 10^3:", lst)
print()

print("3b. Own level exactly L (v_3(c/6) = L), |c| + 1 < F_L^3, by box R; then all-deep at 1; then at L:")
print(f"{'L':>2} {'F_L^3':>11} " + " ".join(f"{'R=' + str(r):>8}" for r in boxes) + "   deep@1 (R=12000)  deep@L (R=12000)")
own_lists = {}
for L in range(1, 6):
    F3 = (6 * 3 ** L - 1) ** 3
    row = []
    for r in boxes:
        row.append(sum(1 for cv, bx in found.items() if v3(cv // 6) == L and cv + 1 < F3 and bx <= r))
    sel = sorted(cv for cv, bx in found.items() if v3(cv // 6) == L and cv + 1 < F3)
    d1 = [cv for cv in sel if deep1(cv)]
    dL = [cv for cv in sel if deep_at(cv - 1, L) and deep_at(cv + 1, L)]
    own_lists[L] = (sel, d1, dL)
    print(f"{L:>2} {F3:>11} " + " ".join(f"{x:>8}" for x in row) + f"   {len(d1):>8}          {len(dL):>8}")
print("manager: own level 17, 27, 31, 39, 36 at R = 12000 (L = 4: 35, 37, 38, 39; L = 5: 23, 28, 33, 36);")
print("         all-deep at the own level 8, 5, 5, 1 at L = 2..5 (twin columns 6, 4, 5, 1).")
print()
print("3c. The columns all-deep at their own level L >= 2, in full (box of first appearance):")
for L in range(2, 6):
    sel, d1, dL = own_lists[L]
    for cv in dL:
        tw = isprime(cv - 1) and isprime(cv + 1)
        print(f"  L={L} 6y={cv:>10} y={cv//6:>9} box={found[cv]:>5}  {fac_str(cv-1)} ; {fac_str(cv+1)}  "
              f"{'twin' if tw else 'tooth'}")
print()
print("3d. Every own-level column with both members all-deep at 1, L = 1..5, with factors (R = 12000):")
for L in range(1, 6):
    sel, d1, dL = own_lists[L]
    print(f"  L={L}: {len(sel)} columns, {len(d1)} all-deep at 1")
    for cv in d1:
        print(f"     {cv:>10} box={found[cv]:>5}  {fac_str(cv-1)} ; {fac_str(cv+1)}"
              f"{'  [deep at L]' if cv in dL else ''}")
