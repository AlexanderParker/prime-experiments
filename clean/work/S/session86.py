"""Session 86 checks (seconds): correction 1 (row-exact baseline at the q = 53 prefix),
the carry above the cut at q = 101 (G1), one off-comb row (G3 at p = 23), the margin 2T/|U| at q = 1009."""
import numpy as np
import sys
sys.path.insert(0, "C:/dev/clean/work/S")
from session85 import omega_sieve  # noqa: E402  (re-runs the session 85 prints)

M = 101 ** 2 * 101 + 10
om, lpf = omega_sieve(M)
lam = np.where(om % 2 == 0, 1, -1).astype(np.int64)
rows53 = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

print("\n== correction 1: row-exact baseline, q = 53 prefix")
n = np.arange(1, (59 * 59 - 1) // 6)
ks = [k for k in range(1, 101) if all((3 * k + 1) % r for r in rows53)]
c11 = cmix = c22 = 0; s = 0; cnt = 0
for k in ks:
    a, b = 6 * n - 1, 6 * (n + k) + 1
    oa, ob = om[a], om[b]
    c11 += ((oa == 1) & (ob == 1)).sum(); c22 += ((oa == 2) & (ob == 2)).sum()
    cmix += (((oa == 1) & (ob == 2)) | ((oa == 2) & (ob == 1))).sum()
    s += (lam[a] * lam[b]).sum(); cnt += len(n)
f = len(n) / cnt
print(f"  shifts {len(ks)}, pairs {cnt}; per 579: (1,1) {c11*f:.1f} mixed {cmix*f:.1f} (2,2) {c22*f:.1f}; mean sign {s/cnt:+.4f}")
lf = 1.0
for r in rows53:
    lf *= (1 - 2 / r) / (1 - 1 / r) ** 2
print(f"  local twin factor over rows 5..53: {lf:.4f}; this run (1,1)/101.5 = {c11*f/101.5:.4f}; the manager's in-prefix 89.2/101.5 = {89.2/101.5:.4f}")

print("\n== G1: carry above the cut, q = 101")
q = 101; c = q ** (2 / 3)
n = np.arange(1, q * q // 6 + 2); L, R = 6 * n - 1, 6 * n + 1
w = (L > q) & (R < q * q); L, R = L[w], R[w]
U = (lpf[L] > c) & (lpf[R] > c)
sU = (lam[L[U]] * lam[R[U]]).sum()
bad = 0
for p in [x for x in range(int(c) + 1, q + 1) if all(x % d for d in range(2, int(x ** 0.5) + 1))]:
    a = p * L; b = a + 2 * p
    op = (lpf[a] > c) & (lpf[b] > c)          # open at c in the gap-2p machine (p > c keeps it)
    if not np.array_equal(op, U) or (lam[a[op]] * lam[b[op]]).sum() != sU:
        bad += 1
print(f"  |U| {U.sum()} sign sum {sU:+d}; rows above the cut with a mismatch: {bad}")

print("\n== G3: off the comb, q = 101, p = 23")
p = 23
a = np.arange(p * q + 1, p * q * q - 2 * p)
a = a[(a % 6 == (-p) % 6) & (a % p != 0)]
b = a + 2 * p
op = (lpf[a] > c) & (lpf[b] > c)
A, B = a[op], b[op]
sg = lam[A] * lam[B]
print(f"  columns {op.sum()} sign sum {sg.sum():+d} mean {sg.mean():+.4f}; one-member means "
      f"{lam[A].mean():+.4f} {lam[B].mean():+.4f} product {lam[A].mean()*lam[B].mean():+.4f}")
print(f"\n== margin at q = 1009: 2T/|U| = 2*8278/19631 = {2*8278/19631:.4f}; "
      f"mean sign - (2 S2/|U| - 1) = {1923/19631 - (2*2499/19631 - 1):.4f}")
