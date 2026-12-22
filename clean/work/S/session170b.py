# Session 170, script b: goal tests at levels 1..5 (no search beyond the band of each level).
#   (1) own-level aligned band columns at L = 1..5: twin and tooth columns, the tooth share;
#   (2) the tooth gears G_L = {d = aN + e prime, e = +-1, d^2 < F^3} and their strike mass sum 2/d, with the bound
#       4 (1 + ln A) / (N - 1), A = the largest a;
#   (3) the tooth set in the band (all w with toothP or toothM), its size against the band;
#   (4) the mirror-offset law: gear aN + e strikes member sign s exactly at w = s e a mod (aN + e), checked on every
#       tooth member found in (1).
# Run: uv run --no-project --with sympy --with numpy python session170b.py > session170b_out.txt
import math
from math import isqrt
import numpy as np
from sympy import isprime

U64 = np.uint64


def powmod_vec(base, d, n):
    res = np.ones_like(n)
    bp = base % n
    dd = d.copy()
    for _ in range(33):
        bit = (dd & U64(1)).astype(bool)
        res = np.where(bit, (res * bp) % n, res)
        bp = (bp * bp) % n
        dd = dd >> U64(1)
    return res


def is_prime_vec(n):
    """deterministic Miller-Rabin for odd 5 <= n < 3215031751 (bases 2, 3, 5, 7)."""
    n = n.astype(U64)
    d = n - U64(1)
    s = np.zeros(n.shape, dtype=np.int64)
    while True:
        ev = (d & U64(1)) == 0
        if not ev.any():
            break
        d = np.where(ev, d >> U64(1), d)
        s += ev
    ok = np.ones(n.shape, dtype=bool)
    for a in (2, 3, 5, 7):
        x = powmod_vec(np.full(n.shape, a, dtype=U64), d, n)
        good = (x == 1) | (x == n - U64(1)) | (n == a)
        for r in range(1, int(s.max()) + 1):
            x = (x * x) % n
            good |= (x == n - U64(1)) & (r < s)
        ok &= good
    return ok


print("Goal tests, levels 1..5. Own level: v_3(y) = L exactly (3 not | w). Band: 6y + 1 >= F^2 and 6y + 1 < F^3.")
print("A member m < F^3 is all-deep at L iff m is prime, or m = d * (m/d) with d in G_L and m/d prime (or d^2 = m).")
print()
summary = []
for L in range(1, 6):
    N = 6 * 3 ** L
    F = N - 1
    F2, F3 = F * F, F ** 3
    root = isqrt(F3)
    G = []
    a = 1
    while a * N - 1 <= root:
        for e in (-1, 1):
            d = a * N + e
            if d <= root and isprime(d):
                G.append((d, a, e))
        a += 1
    A = max(g[1] for g in G)
    mass = sum(2.0 / g[0] for g in G)
    bound = 4.0 * (1 + math.log(A)) / (N - 1)
    # own-level band columns
    wlo = (F2 - 1) // N
    while N * wlo + 1 < F2:
        wlo += 1
    whi = (F3 - 2) // N
    while N * whi + 1 >= F3:
        whi -= 1
    nal = ntw = nto = nto_sq = 0
    per_gear = {g[0]: 0 for g in G}
    offset_ok = offset_bad = 0
    tooth_examples = []
    CH = 200000
    for start in range(wlo, whi + 1, CH):
        w = np.arange(start, min(start + CH, whi + 1), dtype=np.int64)
        w = w[w % 3 != 0]
        mm = (N * w - 1).astype(U64)
        mp = (N * w + 1).astype(U64)
        prm = is_prime_vec(mm)
        prp = is_prime_vec(mp)
        alm = prm.copy()
        alp = prp.copy()
        hitm = np.zeros(w.shape, dtype=np.int64)
        hitp = np.zeros(w.shape, dtype=np.int64)
        for d, a_, e in G:
            dd = U64(d)
            for arr, al, hit in ((mm, alm, hitm), (mp, alp, hitp)):
                div = (arr % dd) == 0
                if div.any():
                    idx = np.nonzero(div)[0]
                    co = arr[idx] // dd
                    okc = np.zeros(idx.shape, dtype=bool)
                    big = co > U64(4)
                    if big.any():
                        okc[big] = is_prime_vec(co[big])
                    # cofactor prime (then it is deep: it is = +-1 mod N since d is)
                    al[idx] |= okc
                    sel = idx[okc]
                    hit[sel] = np.where(hit[sel] == 0, d, hit[sel])
        aligned = alm & alp
        twin = prm & prp
        tooth = aligned & ~twin
        nal += int(aligned.sum())
        ntw += int(twin.sum())
        nto += int(tooth.sum())
        for i in np.nonzero(tooth)[0].tolist():
            for s, hit, arr in ((-1, hitm, mm), (1, hitp, mp)):
                d = int(hit[i])
                if d:
                    per_gear[d] += 1
                    m = int(arr[i])
                    if m == d * d:
                        nto_sq += 1
                    # mirror-offset law: d = aN + e strikes member sign s at w = s e a mod d
                    a_ = (d + 1) // N if (d + 1) % N == 0 else (d - 1) // N
                    e = -1 if (d + 1) % N == 0 else 1
                    if (int(w[i]) - s * e * a_) % d == 0:
                        offset_ok += 1
                    else:
                        offset_bad += 1
            if len(tooth_examples) < 0:
                tooth_examples.append(int(w[i]))
    # tooth set (any w, toothP or toothM) inside the band
    tset = set()
    tset_own = set()
    a = 1
    while a * a * N <= whi + 2 * a + 2:
        b = a
        while a * b * N - (a + b) <= whi:
            for wv in (a * b * N + (a + b), a * b * N - (a + b), a * b * N + (b - a), a * b * N + (a - b)):
                if wlo <= wv <= whi:
                    tset.add(wv)
                    if wv % 3:
                        tset_own.add(wv)
            b += 1
        a += 1
    band_w = whi - wlo + 1
    band_own = band_w - (whi // 3 - (wlo - 1) // 3)
    share = nto / nal if nal else float("nan")
    summary.append((L, N, len(G), A, mass, bound, nal, ntw, nto, nto_sq, share, 3.0 ** -L, len(tset), band_w,
                    len(tset_own), band_own, offset_ok, offset_bad))
    print(f"L = {L}: N = {N}; G_L ({len(G)} gears, a <= {A}): " + ", ".join(f"{d}" for d, _, _ in G))
    print(f"   strike mass sum 2/d over G_L = {mass:.5f}; bound 4(1 + ln A)/(N - 1) = {bound:.5f}")
    print(f"   own-level band columns: aligned {nal}, twin {ntw}, tooth {nto} (square teeth {nto_sq}); tooth share "
          f"{share:.4f}; 3^-L = {3.0 ** -L:.4f}; share * 3^L = {share * 3 ** L:.3f}")
    print(f"   tooth members by striking gear (the smaller factor): " +
          ", ".join(f"{d}: {c}" for d, c in per_gear.items() if c))
    print(f"   mirror-offset law on the tooth members: {offset_ok} hold, {offset_bad} fail")
    print(f"   tooth set in the band: {len(tset)} of {band_w} values of w ({len(tset) / band_w:.4f}); own level "
          f"{len(tset_own)} of {band_own} ({len(tset_own) / band_own:.4f})")
    print()

print("Summary:")
print(f"{'L':>2} {'N':>5} {'|G|':>4} {'A':>3} {'mass':>8} {'bound':>8} {'aligned':>8} {'twin':>7} {'tooth':>6} {'sq':>3} "
      f"{'share':>7} {'3^-L':>7} {'teeth/band(own)':>16}")
for s in summary:
    print(f"{s[0]:>2} {s[1]:>5} {s[2]:>4} {s[3]:>3} {s[4]:>8.5f} {s[5]:>8.5f} {s[6]:>8} {s[7]:>7} {s[8]:>6} {s[9]:>3} "
          f"{s[10]:>7.4f} {s[11]:>7.4f} {s[14] / s[15]:>16.5f}")
