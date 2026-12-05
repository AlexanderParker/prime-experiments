"""Session 29: the parabola family mod m (t1) and the near-square law (t2) at the centres (6 P_s)^2."""
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
SCALES = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [7, 11, 13, 17]
ISP = sieve(2_000_000)
PR = [int(p) for p in np.nonzero(ISP)[0]]


def Ps(s):
    r = 1
    for k in PR:
        if k > s:
            break
        if k >= 5:
            r *= k
    return r


def home_primes(s):
    return [p for p in PR if 5 <= p <= s]


def next_prime(s):
    return next(p for p in PR if p > s)


def divisors_from(fac):
    ds = [1]
    for p, e in fac.items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return ds


def build(s):
    PS = Ps(s)
    X0 = 36 * PS * PS
    half = (PS - 1) // 2
    L = 2 * half + 1
    ii = np.arange(-half, half + 1, dtype=np.int64)
    home = np.ones(L, dtype=bool)
    for k in home_primes(s):
        home &= ((6 * ii + 1) % k != 0) & ((6 * ii - 1) % k != 0)
    R = 6 * PS + 1
    facs = {e: defaultdict(list) for e in (1, -1)}
    for k in PR:
        if k <= s:
            continue
        if k > R:
            break
        inv6 = pow(6, -1, k)
        for e in (1, -1):
            a0 = (((-X0 - e) * inv6) % k + half) % k
            for a in range(a0, L, k):
                if home[a]:
                    facs[e][a].append(k)
    return PS, X0, half, L, home, facs


def factor(N, primes):
    fac = {}
    m = N
    for p in primes:
        e = 0
        while m % p == 0:
            m //= p
            e += 1
        fac[p] = e
    if m > 1:
        fac[m] = fac.get(m, 0) + 1
    return fac


def sd_columns(PS, half):
    out = set()
    a_ = 1
    while (a_ * a_ - 1) // 6 <= half:
        if a_ % 6 in (1, 5) and math.gcd(a_, PS) == 1:
            out.add((1 - a_ * a_) // 6 + half)
        a_ += 1
    return out


def legendre(n, p):
    n %= p
    if n == 0:
        return 0
    return 1 if pow(n, (p - 1) // 2, p) == 1 else -1


def sq_count_formula(p, e):
    if p == 2:
        return (2 ** e + 8) // 6 if e % 2 == 0 else (2 ** e + 10) // 6
    if e % 2 == 0:
        return (p ** (e + 1) + p + 2) // (2 * (p + 1))
    return (p ** (e + 1) + 2 * p + 1) // (2 * (p + 1))


def pp(m):
    for p in PR:
        if m % p == 0:
            e = 0
            while m % p == 0:
                m //= p
                e += 1
            return p, e if m == 1 else None
    return None


def reach_masks(m):
    sq = {x * x % m for x in range(m)}
    masks = []
    for n in range(m):
        mk = 0
        for x in range(m):
            if (x * x - n) % m in sq:
                mk |= 1 << x
        masks.append(mk)
    return sq, masks


if which == "t1":
    # (1a)
    mods = [3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23, 25, 27, 32, 49, 121, 125, 169]
    bad_a = bad_home = bad_sq = 0
    for s in (13, 17):
        PS = Ps(s)
        hp = home_primes(s)
        for m in mods:
            sq = {x * x % m for x in range(m)}
            p, e = pp(m)
            bad_sq += len(sq) != sq_count_formula(p, e)
            for jm in range(m):
                c = jm * (12 * PS + jm) % m
                hit = {(c - q) % m for q in sq}
                bad_a += len(hit) != len(sq)
                if m in hp:
                    bad_home += len([h for h in hit if h % m]) != (m - 1) // 2
    print(f"(1a) |c_j - Sq_m| = |Sq_m|: exceptions {bad_a}; home rows hit (p-1)/2 home-open classes: exceptions {bad_home}; "
          f"|Sq_m| against the formula: exceptions {bad_sq}", flush=True)
    # (1b)
    mods_b = [p for p in PR if 3 <= p <= 61] + [9, 25, 27, 49, 121, 125, 169]
    MASK = {}
    bad_b = 0
    checked = 0
    for m in mods_b + [4, 8, 16, 32, 289]:
        sq, masks = reach_masks(m)
        MASK[m] = masks
        if m in (4, 8, 16, 32, 289):
            continue
        p, e = pp(m)
        for n in range(m):
            r = bin(masks[n]).count("1")
            if n % p == 0:
                if e == 1:
                    checked += 1
                    bad_b += r != p
                continue
            L = legendre(n, p)
            if e == 1:
                f = (p + L) // 2
            else:
                f = p ** (e - 1) * (p - 2 - L) // 2 + (1 + L) * (len(sq) - p ** (e - 1) * (p - 1) // 2)
            checked += 1
            bad_b += r != f
    print(f"(1b) r_m(n) against (p + L)/2, p, and the prime-power formula: {checked} residues, exceptions {bad_b}", flush=True)
    for m in (4, 8, 16, 32):
        print(f"     m = {m}: r(n) for odd n:", {n: bin(MASK[m][n]).count('1') for n in range(1, m, 2)}, flush=True)
    # (1c)
    for s in (11, 13, 17):
        PS, X0, half, L, home, facs = build(s)
        sdc = sd_columns(PS, half)
        hp = home_primes(s)
        H = [16, 9] + [p * p for p in hp]
        U = [p for p in PR if s < p <= 61]
        rows = []
        for a in np.nonzero(home)[0]:
            a = int(a)
            if a in sdc:
                continue
            i = a - half
            Np, Nm = X0 + 6 * i + 1, X0 + 6 * i - 1
            twin = not facs[1].get(a) and not facs[-1].get(a)

            def rho(ms):
                fp = fm = fb = 1.0
                for m in ms:
                    A, B = MASK[m][Np % m], MASK[m][Nm % m]
                    fp *= bin(A).count("1") / m
                    fm *= bin(B).count("1") / m
                    fb *= bin(A & B).count("1") / m
                return fp + fm - fb

            rH = rho(H)
            freeU = all(Np % p and Nm % p for p in U)
            rU = rho(U) if freeU else None
            rows.append((a, twin, rH, rU))
        groups = 10 if s == 17 else 5
        for name, idx in (("rho_H", 2), ("rho_U", 3)):
            sel = [r for r in rows if r[idx] is not None]
            sel.sort(key=lambda r: (r[idx], r[0]))
            tw = sum(r[1] for r in sel)
            overall = tw / len(sel)
            n = len(sel)
            out = []
            for g in range(groups):
                part = sel[g * n // groups:(g + 1) * n // groups]
                sh = sum(r[1] for r in part) / len(part)
                out.append((round(part[0][idx], 4), round(part[-1][idx], 4), len(part), sum(r[1] for r in part),
                            round(sh / overall, 3)))
            minv = sel[0][idx]
            atmin = [r for r in sel if r[idx] == minv]
            print(f"(1c) s = {s}, {name}: {n} columns, {tw} twins, overall share {overall:.4f}; groups (rho from, to, "
                  f"columns, twins, share/overall): {out}; at the minimum rho {minv:.5f}: {len(atmin)} columns, "
                  f"{sum(r[1] for r in atmin)} twins", flush=True)

if which == "t2":
    for s in SCALES:
        PS, X0, half, L, home, facs = build(s)
        P6 = 6 * PS
        W = 3 * PS - 2
        hp = home_primes(s)
        sp = next_prime(s)
        sp2 = next_prime(sp)
        J_top = ((P6 - sp) ** 2 + W) // (2 * sp) + 1

        def col_ok(u):
            if u % 6 == 1:
                i = (u - 1) // 6
            elif u % 6 == 5:
                i = (u + 1) // 6
            else:
                return False
            return abs(i) <= half and bool(home[i + half])

        # (A) factor pairs
        A = set()
        for a in np.nonzero(home)[0]:
            a = int(a)
            i = a - half
            for e in (1, -1):
                pr = facs[e].get(a)
                if not pr:
                    continue
                N = X0 + 6 * i + e
                fac = factor(N, pr)
                r = math.isqrt(N)
                for d in divisors_from(fac):
                    if 2 <= d <= r:
                        b = N // d
                        A.add(((d + b) // 2 - P6, 6 * i + e))
        # (B) direct enumeration
        B = set()
        per_j = defaultdict(int)
        lim1 = min(PS, J_top)
        for j in range(0, lim1 + 1):
            Q = j * (12 * PS + j)
            lo, hi = Q - W, Q + W
            y = math.isqrt(lo) if lo > 0 else 0
            if y * y < lo:
                y += 1
            while y * y <= hi:
                u = Q - y * y
                if col_ok(u):
                    B.add((j, u))
                    per_j[j] += 1
                y += 1
        big_two = []
        CH = 2_000_000
        X0f = float(X0)
        j0 = lim1 + 1
        homearr = home
        while j0 <= J_top:
            j1 = min(J_top, j0 + CH - 1)
            j = np.arange(j0, j1 + 1, dtype=np.int64)
            x = P6 + j
            sq = np.sqrt(j.astype(np.float64) * (12.0 * PS + j.astype(np.float64)))
            alpha = X0f / (x.astype(np.float64) + sq)
            a0 = 2 * np.rint((alpha - 1) / 2).astype(np.int64) + 1
            cnt = np.zeros(len(j), dtype=np.int64)
            for da in (-4, -2, 0, 2, 4):
                a = a0 + da
                u = 2 * a * x - a * a - X0
                m = (a >= 1) & (np.abs(u) <= W) & (a <= x)
                um = u % 6
                m &= (um == 1) | (um == 5)
                e = np.where(um == 1, 1, -1)
                idx = (u - e) // 6 + half
                idx = np.clip(idx, 0, L - 1)
                m &= homearr[idx]
                cnt += m
                for jj, uu in zip(j[m].tolist(), u[m].tolist()):
                    B.add((jj, uu))
            two = np.nonzero(cnt >= 2)[0]
            big_two.extend(j[two].tolist())
            j0 = j1 + 1
        for jj in big_two:
            per_j[jj] = 2
        # (C) runs from I_a
        C = set()
        cut = defaultdict(int)
        runs = {}
        a = 1
        while a <= P6 + 1:
            if a % 2 and a % 3 and math.gcd(a, PS) == 1:
                num_lo = (P6 - a) ** 2 - W
                num_hi = (P6 - a) ** 2 + W
                jlo = max(0, -((-num_lo) // (2 * a)))
                jhi = min(J_top, num_hi // (2 * a))
                hits = []
                for j in range(jlo, jhi + 1):
                    b = 12 * PS + 2 * j - a
                    if b < a:
                        cut["b < a"] += 1
                        continue
                    if b % 3 == 0:
                        cut["3 | b"] += 1
                        continue
                    if math.gcd(b, PS) != 1:
                        cut["home row | b"] += 1
                        continue
                    u = a * b - X0
                    if not col_ok(u):
                        cut["partner member home-struck"] += 1
                        continue
                    C.add((j, u))
                    hits.append(j)
                if hits:
                    runs[a] = (jlo, jhi, hits)
            a += 2
        print(f"s = {s}: P = {PS}, J_top = {J_top}; |A| = {len(A)}, |B| = {len(B)}, |C| = {len(C)}; "
              f"A-B {len(A - B)}, B-A {len(B - A)}, A-C {len(A - C)}, C-A {len(C - A)}", flush=True)
        # thresholds
        B1n = (3 * PS - 4) ** 2 + 12 * PS - 8  # 4 B1
        J1 = next(j for j in range(0, 10 * PS) if 4 * j * (12 * PS + j) > B1n)
        B1pn = (6 * PS - 40) ** 2 + 144 * (3 * PS - 2)  # 144 B1'
        J1p = next(j for j in range(0, 10 * PS) if 144 * j * (12 * PS + j) > B1pn)
        two = [j for j, c in per_j.items() if c >= 2]
        two3 = [j for j in two if j % 3]
        print(f"   J1 = {J1} ({J1 / PS:.4f} P), J1' = {J1p} ({J1p / PS:.4f} P); two-point j: {len(two)}, largest "
              f"{max(two) if two else None}; above J1: {sum(1 for j in two if j >= J1)}; j != 0 mod 3: largest "
              f"{max(two3) if two3 else None}, above J1': {sum(1 for j in two3 if j >= J1p)}", flush=True)
        # residue rules
        bad = defaultdict(int)
        for j, u in B:
            bad["parity"] += (j % 2 == 1) != (u % 4 == 1)
            if u % 8 == 7:
                bad["mod 8 (7)"] += j % 4 != 0
            if u % 8 == 3:
                bad["mod 8 (3)"] += j % 4 != 2
            bad["mod 3"] += (j % 3 == 0) != (u % 3 == 2)
            for p in hp:
                if j % p == 0:
                    bad[f"-u residue mod {p}"] += legendre(-u, p) != 1
        print("   residue-rule exceptions:", dict(bad), flush=True)
        big = [(j, u) for j, u in B if j >= J1]
        nb = len(big)

        def shares(mod):
            c = [0] * mod
            for j, _ in big:
                c[j % mod] += 1
            return [round(v / nb, 4) for v in c]

        print(f"   points with j >= J1: {nb}; j mod 2 {shares(2)}; mod 3 {shares(3)}; mod 5 {shares(5)}; "
              f"mod 7 {shares(7) if s >= 7 else ''}; mod {sp} (first share {shares(sp)[0]}, range "
              f"{min(shares(sp))}..{max(shares(sp))}, 1/p = {1 / sp:.4f}); mod {sp2} (range {min(shares(sp2))}.."
              f"{max(shares(sp2))}, 1/p = {1 / sp2:.4f})", flush=True)
        devs = {}
        for p in hp:
            up = [0] * p
            lo = [0] * p
            for jr in range(p):
                for yr in range(p):
                    ur = (jr * jr - yr * yr) % p
                    up[jr] += bool(ur and (ur - 2) % p)
                    lo[jr] += bool(ur and (ur + 2) % p)
            tot = 2 * (p - 1) * (p - 2)
            sh = shares(p)
            devs[p] = round(max(abs(sh[r] - (up[r] + lo[r]) / tot) for r in range(p)), 4)
        print("   j mod home rows: max deviation from the partner-corrected weights:", devs, flush=True)
        # fractional-part form
        worst = 0.0
        tmax = 0.0
        for j, u in big:
            x = P6 + j
            Q = j * (12 * PS + j)
            rq = math.sqrt(Q)
            al = X0 / (x + rq)
            y = math.isqrt(Q - u)
            a = x - y
            t = a - al
            worst = max(worst, abs(abs(t) * (rq + y) - abs(u)))
            tmax = max(tmax, abs(t))
        print(f"   fractional form: max | |a - alpha|(sqrt Q + y) - |u| | = {worst:.2e}; max |a - alpha| = {tmax:.4f}",
              flush=True)
        print("   cuts inside the I_a (j in I_a, a admissible, no strike):", dict(cut), flush=True)
        small = sorted(runs)[:6]
        for a in small:
            jlo, jhi, hits = runs[a]
            us = sorted(a * (12 * PS + 2 * j - a) - X0 for j in hits)
            steps = sorted({us[k + 1] - us[k] for k in range(len(us) - 1)})[:4]
            print(f"   run a = {a}: I_a = [{jlo}, {jhi}] ({jhi - jlo + 1} j), j_a = {(P6 - a) ** 2 / (2 * a):.1f}, "
                  f"landing {len(hits)}; u steps (smallest) {steps}", flush=True)
        with open(f"C:/dev/clean/work/R1/s29_points_{s}.csv", "w") as fh:
            fh.write("j,a,b,u\n")
            for j, u in sorted(big):
                x = P6 + j
                y = math.isqrt(j * (12 * PS + j) - u)
                fh.write(f"{j},{x - y},{x + y},{u}\n")
        del A, B, C, facs
