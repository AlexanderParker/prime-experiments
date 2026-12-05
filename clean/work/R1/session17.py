"""Session 17: the whole machine of h in the coordinate h mod k."""
import json
import math
import sys
from collections import Counter
from itertools import combinations

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(30000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def run(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r


def frame_open_x(x):
    p = (x - 1) // 6
    return p % 2 == 1 and p % 3 != 0 and x % 5 not in (0, 1, 2) and x % 7 not in (0, 1, 2)


def C(k, j):
    return [c for c in range(1, k) if (c * c + 6 * j) % k in (0, 1, 2)]


def first_offsets(h, n):
    """First n frame-open offsets of h's union with their rows r(j), and J."""
    r = run(h)
    J = (r[4] ** 2 - h * h) // 6
    out = []
    j = 0
    while len(out) < n and j < J:
        x = h * h + 6 * j
        if frame_open_x(x):
            out.append((j, max(q for q in r[:4] if q * q <= x)))
        j += 1
    return r, J, out


def det_strike(h, j, rj):
    """Smallest row k >= h (k <= rj) striking j (deterministic phases), else None."""
    x = h * h + 6 * j
    for k in P:
        if k < h:
            continue
        if k > rj:
            break
        if x % k in (0, 1, 2):
            return k
    return None


if which == "t1":
    HS = [q for q in P if 17 <= q <= 2000]
    meas = Counter()
    pred = Counter()
    var = Counter()
    lines = []
    for h in HS:
        r, J, offs = first_offsets(h, 10)
        # j_min by direct test (all rows up to r(j))
        jmin = None
        j = 0
        while jmin is None and j < J:
            x = h * h + 6 * j
            if frame_open_x(x):
                rj = max(q for q in r[:4] if q * q <= x)
                if not any(x % k in (0, 1, 2) for k in P if 11 <= k <= rj):
                    jmin = j
            j += 1
        desc = []
        for j, rj in offs:
            x = h * h + 6 * j
            hit = next((k for k in P if 11 <= k <= rj and x % k in (0, 1, 2)), None)
            key = hit if hit is not None and hit <= 31 else ("open" if hit is None else ">31")
            meas[key] += 1
            # prediction
            miss = 1.0
            for k in P:
                if k < 11:
                    continue
                if k >= h:
                    break
                pk = len(C(k, j)) / (k - 1)
                pr = miss * pk
                kk = k if k <= 31 else ">31"
                pred[kk] += pr
                var[kk] += pr * (1 - pr)
                miss *= 1 - pk
            dk = det_strike(h, j, rj)
            kk = "open" if dk is None else (dk if dk <= 31 else ">31")
            pred[kk] += miss
            var[kk] += miss * (1 - miss)
            if hit is None:
                desc.append(f"j={j}: OPEN")
            else:
                desc.append(f"j={j}: {hit} (h mod {hit} = {h % hit}, classes {C(hit, j) if hit < h else 'phase ' + str(h * h % hit)})")
        lines.append(f"h={h} j_min={jmin} J={J}: " + "; ".join(desc))
    open("C:/dev/clean/work/R1/s17_first.txt", "w").write("\n".join(lines) + "\n")
    print("first striking row over the first ten frame-open offsets of every h in [17, 2000]:")
    for key in [11, 13, 17, 19, 23, 29, 31, ">31", "open"]:
        sd = math.sqrt(var[key])
        print(f"  {key}: measured {meas[key]}, predicted {pred[key]:.1f} (sd {sd:.1f}, z {(meas[key] - pred[key]) / sd if sd else 0:+.2f})")
    print("pairs:", sum(meas.values()))

if which == "t2":
    bad = tot = 0
    for k in [q for q in P if 5 <= q <= 400]:
        Cs = [set(C(k, j)) for j in range(k)]
        for d in range(1, 301):
            sd = 6 * d % k
            s = next((s for s in (-2, -1, 0, 1, 2) if (6 * d - s) % k == 0), None)
            for j in range(k):
                direct = Cs[j] & Cs[(j + d) % k]
                if s is None:
                    law = set()
                else:
                    T = {0, 1, 2} & {(-s) % k, (1 - s) % k, (2 - s) % k}
                    law = {c for c in range(1, k) if (c * c + 6 * j) % k in T}
                tot += 1
                bad += direct != law
    print(f"overlap law: {tot} (k, d, j) cases, mismatches {bad}")

if which == "t3":
    HS = [q for q in P if 17 <= q <= 2000]
    TM = 6
    sumP = [0.0] * (TM + 1)
    varP = [0.0] * (TM + 1)
    meas = [0] * (TM + 1)
    idx_pred = Counter()
    idx_var = Counter()
    idx_meas = Counter()
    pair_bad = 0
    for h in HS:
        r, J, offs = first_offsets(h, TM)
        rows = [k for k in P if 11 <= k < h]
        Cs = {k: [set(C(k, j)) for j, _ in offs] for k in rows}
        det = [det_strike(h, j, rj) is not None for j, rj in offs]
        # overlap-law check on the pair unions
        for k in rows:
            for a in range(len(offs)):
                for b in range(a + 1, len(offs)):
                    d = offs[b][0] - offs[a][0]
                    s = next((s for s in (-2, -1, 0, 1, 2) if (6 * d - s) % k == 0), None)
                    ov = 0 if s is None else len([c for c in range(1, k) if (c * c + 6 * offs[a][0]) % k in
                                                   ({0, 1, 2} & {(-s) % k, (1 - s) % k, (2 - s) % k})])
                    pair_bad += len(Cs[k][a] | Cs[k][b]) != len(Cs[k][a]) + len(Cs[k][b]) - ov
        PT = [1.0]
        for T in range(1, len(offs) + 1):
            tot = 0.0
            for size in range(0, T + 1):
                for A in combinations(range(T), size):
                    if any(det[i] for i in A):
                        continue
                    pr = 1.0
                    for k in rows:
                        u = set()
                        for i in A:
                            u |= Cs[k][i]
                        pr *= 1 - len(u) / (k - 1)
                    tot += (-1) ** size * pr
            PT.append(tot)
        # measured: struck flags of the first offsets
        struck = []
        for j, rj in offs:
            x = h * h + 6 * j
            struck.append(any(x % k in (0, 1, 2) for k in P if 11 <= k <= rj))
        for T in range(1, len(offs) + 1):
            sumP[T] += PT[T]
            varP[T] += PT[T] * (1 - PT[T])
            meas[T] += all(struck[:T])
        for i in range(1, min(5, len(offs)) + 1):
            q = PT[i - 1] - PT[i]
            idx_pred[i] += q
            idx_var[i] += q * (1 - q)
        fo = next((i + 1 for i, s_ in enumerate(struck) if not s_), None)
        if fo is not None and fo <= 5:
            idx_meas[fo] += 1
    print(f"pair unions against the overlap law: mismatches {pair_bad}")
    for T in range(1, 5):
        sd = math.sqrt(varP[T])
        print(f"T = {T}: h with the first T frame-open offsets all struck: measured {meas[T]} of {len(HS)}, "
              f"predicted {sumP[T]:.1f} (sd {sd:.1f}, z {(meas[T] - sumP[T]) / sd:+.2f}); share {meas[T] / len(HS):.3f} vs {sumP[T] / len(HS):.3f}")
    for i in range(1, 6):
        sd = math.sqrt(idx_var[i])
        print(f"first open = frame-open offset no. {i}: measured {idx_meas[i]}, predicted {idx_pred[i]:.1f} (sd {sd:.1f}, z {(idx_meas[i] - idx_pred[i]) / sd:+.2f})")
