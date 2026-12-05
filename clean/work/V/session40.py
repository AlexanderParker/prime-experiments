"""Session 40: separation depth of the real path from the covering paths of S_g, with the control over passing vectors."""
import math
import sys
from collections import Counter

import numpy as np

g = int(sys.argv[1]) if len(sys.argv) > 1 else 29
NEXT = {17: 19, 29: 31}


def isprime(n):
    return n >= 2 and all(n % f for f in range(2, math.isqrt(n) + 1))


H = [h for h in range(5, g + 1) if isprime(h)]
gp = NEXT[g]
hi = (gp * gp - g * g) // 6 - 1
FULL = (1 << hi) - 1


def mask(h, phi):
    m = 0
    for i in range(1, hi + 1):
        if (phi + 6 * i) % h in (0, 2):
            m |= 1 << (i - 1)
    return m


choices = [sorted({(r * r) % h for r in range(1, h)}) if h != g else [0] for h in H]
sizes = [len(c) for c in choices]
cmask = [np.array([mask(h, p) for p in ch], dtype=np.int64) for h, ch in zip(H, choices)]

# struck mask per depth for every full vector (index = mixed radix over sizes, first gear most significant)
n = int(np.prod(sizes))
idx = np.arange(n, dtype=np.int64)
digits = []
rem = idx.copy()
for s_ in reversed(sizes):
    digits.append(rem % s_)
    rem //= s_
digits = list(reversed(digits))
acc = np.zeros(n, dtype=np.int64)
U = []
for k in range(len(H)):
    acc = acc | cmask[k][digits[k]]
    U.append(FULL & ~acc)
cov = U[-1] == 0
print(f"g = {g}: gears {H}, offsets 1..{hi}, vectors {n}, covering {int(cov.sum())}, passing {int((~cov).sum())}",
      flush=True)
covU = [set(U[k][cov].tolist()) for k in range(len(H))]
# prefix sets of covering vectors
pref = []
code = np.zeros(n, dtype=np.int64)
for k in range(len(H)):
    code = code * sizes[k] + digits[k]
    pref.append((code.copy(), set(code[cov].tolist())))

real_phi = [(g * g) % h for h in H]
real_idx = 0
for k, h in enumerate(H):
    real_idx = real_idx * sizes[k] + choices[k].index(real_phi[k])


def depth_of(i, use):
    for k in range(len(H)):
        if use == "U":
            if U[k][i] not in covU[k]:
                return k
        else:
            if pref[k][0][i] not in pref[k][1]:
                return k
    return None


# vectorised depths
depU = np.full(n, -1)
depP = np.full(n, -1)
for k in range(len(H)):
    inU = np.isin(U[k], np.array(sorted(covU[k]), dtype=np.int64))
    inP = np.isin(pref[k][0], np.array(sorted(pref[k][1]), dtype=np.int64))
    depU = np.where((depU < 0) & ~inU, k, depU)
    depP = np.where((depP < 0) & ~inP, k, depP)
rU, rP = int(depU[real_idx]), int(depP[real_idx])
pas = ~cov
distU = Counter(depU[pas].tolist())
distP = Counter(depP[pas].tolist())
share_ge = float((depU[pas] >= rU).mean())
print(f"real phases {real_phi}; real uncovered sets by depth "
      f"{[sorted(i + 1 for i in range(hi) if (int(U[k][real_idx]) >> i) & 1) for k in range(len(H))]}", flush=True)
print(f"real uncovered-set depth: gear {H[rU]}; real phase-prefix depth: gear {H[rP]}", flush=True)
print(f"passing vectors, uncovered-set depth by gear: {dict((H[k], v) for k, v in sorted(distU.items()))}", flush=True)
print(f"passing vectors, phase-prefix depth by gear: {dict((H[k], v) for k, v in sorted(distP.items()))}", flush=True)
print(f"share of passing vectors with uncovered-set depth >= the real depth: {share_ge:.4f}", flush=True)
# mechanism at the real separating gear
k = rU
prevU = int(U[k - 1][real_idx]) if k > 0 else FULL
same = np.nonzero(cov & (U[k - 1] == prevU))[0] if k > 0 else np.nonzero(cov)[0]
rows = Counter()
for c in same.tolist():
    phic = choices[k][digits[k][c]]
    kept = [i + 1 for i in range(hi) if (int(U[k][real_idx]) >> i) & 1 and not (int(U[k][c]) >> i) & 1]
    rows[(phic, tuple(kept))] += 1
print(f"at gear {H[k]}: real phase {real_phi[k]}, real U = "
      f"{sorted(i + 1 for i in range(hi) if (int(U[k][real_idx]) >> i) & 1)}; covering vectors with the real U at the "
      f"previous gear: {len(same)}; (their phase at {H[k]}, offsets the real keeps that they strike): {dict(rows)}",
      flush=True)
