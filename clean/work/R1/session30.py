"""Session 30: the top rows as their own part. Modes: pts s (write the points of (A)), t1, t2, t3 (read them)."""
import csv
import math
import sys
from collections import defaultdict

_argv = sys.argv
sys.argv = [_argv[0], "none"]
import session29 as S  # noqa: E402  (its module code runs nothing for mode "none")
sys.argv = _argv

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17]


def J1_of(PS):
    B = (3 * PS - 4) ** 2 + 12 * PS - 8
    return next(j for j in range(0, 10 * PS) if 4 * j * (12 * PS + j) > B)


def load(s):
    pts = []
    with open(f"C:/dev/clean/work/R1/s30_pts_{s}.csv") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            pts.append(tuple(int(v) for v in row))
    return pts  # (u, a, b, j, y)


def member_ok(v, PS, half):
    """v is a member value of the period, prime to P."""
    if v % 6 not in (1, 5) or abs(v) > 3 * PS - 2:
        return False
    return math.gcd(v, PS) == 1


def col_ok(u, PS, half):
    if not member_ok(u, PS, half):
        return False
    partner = u - 2 if u % 6 == 1 else u + 2
    i = (u - 1) // 6 if u % 6 == 1 else (u + 1) // 6
    return abs(i) <= half and member_ok(partner, PS, half)


if which == "pts":
    for s in SCALES:
        PS, X0, half, L, home, facs = S.build(s)
        P6 = 6 * PS
        n = 0
        with open(f"C:/dev/clean/work/R1/s30_pts_{s}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["u", "a", "b", "j", "y"])
            for col in range(L):
                if not home[col]:
                    continue
                i = col - half
                for e in (1, -1):
                    pr = facs[e].get(col)
                    if not pr:
                        continue
                    N = X0 + 6 * i + e
                    fac = S.factor(N, pr)
                    r = math.isqrt(N)
                    for d in S.divisors_from(fac):
                        if 2 <= d <= r:
                            b = N // d
                            w.writerow([6 * i + e, d, b, (d + b) // 2 - P6, (b - d) // 2])
                            n += 1
        print(f"s = {s}: {n} points written", flush=True)
        del facs, home

if which == "t1":
    for s in SCALES:
        PS = S.Ps(s)
        P6, W = 6 * PS, 3 * PS - 2
        pts = load(s)
        J1 = J1_of(PS)
        X1 = P6 + J1
        QJ1 = J1 * (12 * PS + J1)
        bad = 0
        for u, a, b, j, y in pts:
            m = X1 - a
            above = (m <= 0) or (QJ1 - u > m * m)  # a > X1 - sqrt(QJ1 - u)
            bad += (j < J1) != above
        amax_hi = max(a for u, a, b, j, y in pts if j >= J1)
        amin_lo = min(a for u, a, b, j, y in pts if j < J1)
        lo_band = X1 - math.sqrt(QJ1 + W)
        hi_band = X1 - math.sqrt(QJ1 - W)
        inband = sorted((a, j, u) for u, a, b, j, y in pts if lo_band < a <= hi_band)
        print(f"s = {s}: P = {PS}, J1 = {J1}; (1a) exceptions {bad} over {len(pts)} points; (1b) largest a with j >= J1: "
              f"{amax_hi} ({amax_hi / PS:.4f} P), smallest a with j < J1: {amin_lo} ({amin_lo / PS:.4f} P), clean: "
              f"{amax_hi < amin_lo}; band a1(-W)..a1(W) = {lo_band:.2f}..{hi_band:.2f} ({lo_band / PS:.4f}P..{hi_band / PS:.4f}P,"
              f" width {hi_band - lo_band:.3f}); points in the band (a, j, u): {inband}", flush=True)

if which == "t2":
    for s in SCALES:
        PS = S.Ps(s)
        P6, W = 6 * PS, 3 * PS - 2
        half = (PS - 1) // 2
        hp = S.home_primes(s)
        pts = load(s)
        topA = {(j, u) for u, a, b, j, y in pts if a > 3 * PS - 2}
        mult = defaultdict(int)
        for u, a, b, j, y in pts:
            if a > 3 * PS - 2:
                mult[a] += 1
        built = set()
        built_info = {}
        cut = defaultdict(int)
        cand = 0
        for d in range(1, 3 * PS + 1, 2):
            a = P6 - d
            j = (d * d + a) // (2 * a)  # nearest integer to d^2/(2a)
            u = 2 * j * a - d * d
            if abs(u) > W:
                continue
            cand += 1
            reason = None
            for p in [3] + hp:
                if d % p == 0:
                    reason = "d = 0 mod p"
                    break
                if (d + 2 * j) % p == 0:
                    reason = "d = -2j mod p"
                    break
            if reason is None and not col_ok(u, PS, half):
                reason = "partner member home-struck"
            if reason:
                cut[reason] += 1
                continue
            built.add((j, u))
            built_info[(j, u)] = d
        bad3 = 0
        for (j, u), d in built_info.items():
            if j % 3 == 0:
                bad3 += u % 3 != 2
            else:
                bad3 += (u % 3 != 1) or ((d + j) % 3 != 0)
        sd = sorted(-u for (j, u) in built if j == 0)
        sd_ok = all(math.isqrt(v) ** 2 == v for v in sd)
        a_sd = [a for u, a, b, j, y in pts if j == 0]
        print(f"s = {s}: top candidates {cand}, built {len(built)}, (A) top points {len(topA)}; differences built-A "
              f"{len(built - topA)}, A-built {len(topA - built)}; top rows with two or more points in (A): "
              f"{sum(1 for v in mult.values() if v > 1)}; cuts {dict(cut)}", flush=True)
        print(f"   bundle j = 0: {len(sd)} points, all u = -d^2: {sd_ok}; (A) points at j = 0: {len(a_sd)}; "
              f"mod-3 split exceptions {bad3}; bundles holding points: {len({j for j, u in built})}, largest top j "
              f"{max(j for j, u in built)} ({max(j for j, u in built) / PS:.3f} P)", flush=True)

if which == "t3":
    for s in SCALES:
        PS = S.Ps(s)
        P6, W = 6 * PS, 3 * PS - 2
        half = (PS - 1) // 2
        pts = load(s)
        on = defaultdict(list)  # member u -> [(j, y, a)]
        for u, a, b, j, y in pts:
            on[u].append((j, y, a))
        cols = [u for u in on if u % 6 == 1 and (u - 2) in on]
        bad6 = 0
        adj = {}
        bad_adj = 0
        per_tc = defaultdict(list)
        top_cols = 0
        top_k = defaultdict(int)
        for up in cols:
            lo = up - 2
            for (j, y, a) in on[up]:
                for (jp, yp, ap) in on[lo]:
                    bad6 += (j - jp) % 6 not in (1, 5)
                    if abs(j - jp) == 1:
                        m = min(j, jp)
                        if j < jp:  # parabola m holds the upper member: m = 2 mod 3, c = 3
                            yy, yyp, c = y, yp, 3
                        else:  # parabola m holds the lower member: m = 0 mod 3, c = -1
                            yy, yyp, c = yp, y, -1
                        t = yyp - yy
                        ok = (m % 3 == (2 if c == 3 else 0)) and t >= 3 and t % 2 == 1 and \
                            t * (2 * yy + t) == 12 * PS + 2 * m + c
                        bad_adj += not ok
                        adj[(up, m)] = (t, c)
                        per_tc[(t, c)].append(up)
            if any(a > 3 * PS - 2 for (_, _, a) in on[up]) and any(a > 3 * PS - 2 for (_, _, a) in on[lo]):
                top_cols += 1
                ks = {abs(j - jp) for (j, _, a) in on[up] if a > 3 * PS - 2
                      for (jp, _, ap) in on[lo] if ap > 3 * PS - 2}
                top_k[min(ks)] += 1
        multi_tc = sum(1 for v in per_tc.values() if len(set(v)) > 1)
        # construction from (t, c) alone
        built = set()
        tmax = math.isqrt(12 * PS + 3) + 2
        for t in range(3, tmax + 1, 2):
            for c, jres in ((-1, 0), (3, 2)):
                K = 12 * PS + c - t * t
                A2 = 1 - 1 / (t * t)
                B2 = 12 * PS - K / (t * t)
                C2 = -K * K / (4 * t * t)
                r = (-B2 + math.sqrt(B2 * B2 - 4 * A2 * C2)) / (2 * A2)
                for j in range(max(0, math.floor(r) - 3), math.ceil(r) + 4):
                    if j % 3 != jres:
                        continue
                    num = 12 * PS + 2 * j + c
                    if num % t:
                        continue
                    q = num // t - t
                    if q < 0 or q % 2:
                        continue
                    y = q // 2
                    yp = y + t
                    u1 = j * (12 * PS + j) - y * y
                    u2 = (j + 1) * (12 * PS + j + 1) - yp * yp
                    if abs(u1) > W or abs(u2) > W:
                        continue
                    a1_ = P6 + j - y
                    a2_ = P6 + j + 1 - yp
                    if a1_ < 2 or a2_ < 2:
                        continue
                    up = u1 if c == 3 else u2
                    if not col_ok(up, PS, half):
                        continue
                    built.add((up, j))
        A_adj = set(adj)
        print(f"s = {s}: doubly struck columns {len(cols)}; pairs with j - j' not 1, 5 mod 6: {bad6}; adjacent pairs "
              f"{len(A_adj)} on {len({u for u, m in A_adj})} columns ({len({u for u, m in A_adj}) / max(1, len(cols)):.4%}),"
              f" bound 2 sqrt(12P) = {2 * math.isqrt(12 * PS)}; relation exceptions {bad_adj}; (t, c) with two columns "
              f"{multi_tc}; built from (t, c) {len(built)}; differences built-A {len(built - A_adj)}, A-built "
              f"{len(A_adj - built)}", flush=True)
        print(f"   adjacent pairs (column u+, m, t, c): {sorted((u, m) + adj[(u, m)] for (u, m) in A_adj)[:12]}", flush=True)
        print(f"   both members on top rows: {top_cols} columns; smallest |j - j'| among their top pairs: "
              f"{dict(sorted(top_k.items())[:12])}", flush=True)
