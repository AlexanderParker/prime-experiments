"""R.1 gear columns and R.1.1 mutual strikes.

Gear column of gear p: column p = (6p - 1, 6p + 1).
GC_q: some prime p with p <= q < 6p - 1 has 6p - 1 and 6p + 1 both prime.

Usage: uv run --no-project --with numpy python gear_columns.py [QMAX]
"""
import sys
import numpy as np


def sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    s[4::2] = False
    for i in range(3, int(n ** 0.5) + 1, 2):
        if s[i]:
            s[i * i :: 2 * i] = False
    return s


def gate(isp):
    # Lemma 27(c): revealed gears 7..79 are exactly 7, 11, 13, 79.
    rev = []
    for g in range(7, 80):
        if not isp[g]:
            continue
        if g * g % 30 == 1:
            a, b = 28, 30
        else:
            a, b = 10, 12
        if isp[g * g + a] and isp[g * g + b]:
            rev.append(g)
    assert rev == [7, 11, 13, 79], rev
    # Lemma 27(d): twin nodes in [29, 199].
    tn = [s for s in range(29, 200) if isp[s] and isp[s + 2]]
    assert tn == [29, 41, 59, 71, 101, 107, 137, 149, 179, 191, 197], tn
    print("gate: Lemma 27(c) and 27(d) reproduced")


def main():
    qmax = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 8
    isp = sieve(6 * qmax + 2)
    gate(isp)

    # R.1: open gear columns
    p = np.nonzero(isp[: qmax + 1])[0]
    open_mask = isp[6 * p - 1] & isp[6 * p + 1]
    og = p[open_mask]
    print("open gear columns <= qmax:", len(og), "first:", og[:12].tolist())
    # GC_q fails iff consecutive open a < b with a prime q in [6a - 1, b - 1], q >= 7
    primes = p
    fails = []
    for a, b in zip(og[:-1], og[1:]):
        lo, hi = 6 * a - 1, b - 1
        if lo <= hi:
            i = np.searchsorted(primes, max(lo, 7))
            if i < len(primes) and primes[i] <= hi:
                fails.append((int(a), int(b), int(primes[i])))
    # also check q from 7 up to first open column region
    print("GC_q failures (a, b, first failing q):", len(fails), fails[:20])
    ratios = og[1:] / og[:-1]
    print("max ratio all:", float(ratios.max()), "at", int(og[:-1][ratios.argmax()]))
    big = og[:-1] >= 100
    print("max ratio p>=100:", float(ratios[big].max()), "at", int(og[:-1][big][ratios[big].argmax()]))
    for lo in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
        m = og[:-1] >= lo
        if m.any():
            print(f"  max ratio p>={lo}:", round(float(ratios[m].max()), 5))
    gaps = np.diff(og)
    print("max gap between open gear columns:", int(gaps.max()), "after", int(og[:-1][gaps.argmax()]))

    # R.1.1: mutual strikes, g <= 1e5
    G = 10 ** 5
    gp = [int(x) for x in p[(p >= 5) & (p <= G)]]
    mutual = []
    for g in gp:
        for e in (-1, 1):
            v = 6 * g + e
            # all prime h < g dividing v
            x = v
            f = 5
            hs = set()
            while f * f <= x:
                while x % f == 0:
                    hs.add(f)
                    x //= f
                f += 2 if f > 2 else 1
            if x > 1:
                hs.add(x)
            for h in hs:
                if 5 <= h < g and ((36 * h * h - 1) % g == 0):
                    mutual.append((h, g))
    mutual = sorted(set(mutual))
    print("mutual strike pairs (h, g), g <= 1e5:", len(mutual), mutual)

    # elimination list: h (c d - 36) = c e1 + 6 e2, c in 1..5
    elim = set()
    for c in range(1, 6):
        for e1 in (-1, 1):
            for e2 in (-1, 1):
                for h in (5, 7, 11):
                    if (6 * h + e2) % c:
                        continue
                    g = (6 * h + e2) // c
                    if g > h and isp[g] and (6 * g + e1) % h == 0:
                        elim.add((h, g))
    elim = sorted(elim)
    print("elimination list:", elim, "equal:", elim == mutual)


if __name__ == "__main__":
    main()
