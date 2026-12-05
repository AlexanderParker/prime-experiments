"""Session 51, line S: the count of runs.

Twin machine 5..q in column coordinates: row p strikes the columns c = +-u_p (mod p), u_p = 6^-1 mod p.
Tooth distance a_p = 2 u_p = 3^-1 (mod p). A phase f of row p strikes the relative columns f and f + a_p.

Parts (run from work/S):
  AB  <cache>   owner's runs A and B from the gap histograms, q = 5..29
  D             the product inequality on pairs of column sets, two routes
  E   q         pi_L, the bound of E and the row-by-row table of the next column (test 3), machine 5..q
  V   Q         the second moment of the first lap for every prime q <= Q (test 2)
"""
import math
import random
import sys
import time
from fractions import Fraction

import numpy as np

import session49 as s49

PR = [5, 7, 11, 13, 17, 19, 23, 29]
T0 = time.time()


def u(p):
    return pow(6, -1, p)


def a_of(p):
    return pow(3, -1, p)


def window(q):
    """W(q): the columns c with q < 6c - 1 and 6c + 1 <= q^2."""
    return (q * q - 1) // 6 - ((q + 1) // 6 + 1) + 1


def rho_of(q, lnP):
    k = window(q) // q
    return math.exp(-lnP / k) if k >= 1 else None


def hist_of(q, cache):
    P, first, d = s49.gaps(q, cache)
    cnt = np.bincount(d)
    return P, [int(v) for v in cnt]


def N_of(cnt):
    F = len(cnt) - 1
    return [sum(cnt[g] * (g - L) for g in range(L + 1, F + 1)) for L in range(F + 2)]


# ---------------------------------------------------------------- A and B
def part_ab(cache):
    print("== Owner's runs A and B from the gap histograms ==")
    for q in PR:
        rows = [p for p in PR if p <= q]
        P, cnt = hist_of(q, cache)
        F = len(cnt) - 1
        A = sum(cnt)
        N = N_of(cnt)
        assert N[0] == P and N[1] == P - A and N[F] == 0 and A == math.prod(p - 2 for p in rows)
        if q <= 19:                                   # gate: the definition
            struck = np.zeros(P, dtype=bool)
            for p in rows:
                struck[u(p)::p] = True
                struck[(-u(p)) % p::p] = True
            run = np.ones(P, dtype=bool)
            for L in range(1, F + 1):
                run &= np.roll(struck, -(L - 1))
                assert int(run.sum()) == N[L], (q, L)
        d = Fraction(A, P)
        h = [Fraction(N[L] - N[L + 1], N[L]) for L in range(F)]
        exc = [L for L in range(F) if h[L] < d]
        best = min(range(1, F), key=lambda L: h[L]) if F > 1 else None
        lnP = math.log(P)
        rho = rho_of(q, lnP)
        line = f"q={q:2d} P={P} F={F} d={float(d):.6f} hazard exceptions={len(exc)}"
        if best is not None:
            line += f" least h/d (L>=1) = {float(h[best] / d):.3f} at L={best}; h/d at L=F-1: {float(h[F - 1] / d):.3f}"
            line += f"; card's floor 1/(1-d/3) = {1 / (1 - float(d) / 3):.4f}"
        print(line)
        if rho is not None:
            rat = [(Fraction(N[a + q], N[a]) if a + q <= F else Fraction(0), a) for a in range(F)]
            mx = max(rat)
            eta = 1 - rho ** (1 / q)
            print(f"      W={window(q)} floor(W/q)={window(q) // q} rho={rho:.6f} largest N(a+q)/N(a) = {float(mx[0]):.6f}"
                  f" at a={mx[1]}; eta={eta:.4f} least h (L>=1)={float(min(h[1:])) if F > 1 else 0:.4f}"
                  f" least h (all L)={float(min(h)):.4f}")
        # B
        pairs = [(a, b) for a in range(1, F) for b in range(a, F) if a + b < F]
        if pairs:
            vals = [(Fraction(N[a] * N[b], N[a + b] * P), a, b) for a, b in pairs]
            bad = [v for v in vals if v[0] < 1]
            mn = min(vals)
            print(f"      B: pairs={len(vals)} exceptions={len(bad)} closest {float(mn[0]):.3f} at (a,b)=({mn[1]},{mn[2]})"
                  + (f"; exceptions: {[(a, b, round(float(r), 3)) for r, a, b in bad]}" if bad else ""))
    print(f"[{time.time() - T0:.0f}s]")


# ---------------------------------------------------------------- D
def struck_count_formula(rows, S):
    """Number of phase vectors striking every column of S: inclusion and exclusion over the open subsets."""
    S = sorted(set(S))
    n = len(S)
    masks = []
    for p in rows:
        a = a_of(p)
        masks.append([(1 << (x % p)) | (1 << ((x - a) % p)) for x in S])
    total = 0
    acc = [[0] * len(rows)]
    for m in range(1, 1 << n):
        low = (m & -m).bit_length() - 1
        prev = acc[m & (m - 1)]
        acc.append([prev[i] | masks[i][low] for i in range(len(rows))])
    for m in range(1 << n):
        term = 1
        for i, p in enumerate(rows):
            term *= p - bin(acc[m][i]).count("1")
        total += -term if bin(m).count("1") & 1 else term
    return total


def struck_count_def(struck, S):
    out = np.ones(len(struck), dtype=bool)
    for x in set(S):
        out &= np.roll(struck, -x)
    return int(out.sum())


def shares(rows, S1, S2):
    for p in rows:
        a = a_of(p)
        bad = {0, a, p - a}
        for x in S1:
            for y in S2:
                if (x - y) % p in bad:
                    return True
    return False


def part_d():
    print("== D: P(S1 and S2 struck) against P(S1 struck) P(S2 struck) ==")
    rng = random.Random(51)
    rowsets = [[5, 7], [5, 7, 11], [5, 7, 11, 13], [5, 7, 11, 13, 17], [5, 7, 11, 13, 17, 19],
               [5, 7, 11, 13, 17, 19, 23], [7, 11, 13], [11, 13], [17, 19, 23], [11, 13, 17, 19, 23]]
    tot = {"free": [0, 0, Fraction(0)], "shared": [0, 0, Fraction(0)]}
    for rows in rowsets:
        P = math.prod(rows)
        pairs = []
        for dl in range(1, 61):
            pairs.append(([0], [dl]))
        for L in range(1, 7):
            for y in range(L, L + 31):
                pairs.append((list(range(L)), [y]))
        for _ in range(500):
            k1, k2 = rng.randint(1, 3), rng.randint(1, 3)
            pairs.append((rng.sample(range(40), k1), rng.sample(range(40), k2)))
        for a in range(1, 7):
            for b in range(1, 7):
                pairs.append((list(range(a)), list(range(a, a + b))))
        use_def = P <= 2_000_000
        struck = None
        if use_def or P <= 40_000_000:
            struck = np.zeros(P, dtype=bool)
            for p in rows:
                struck[0::p] = True          # relative frame: phase 0 strikes 0 and a_p
                struck[a_of(p)::p] = True
        res = {"free": [0, 0, Fraction(0), None], "shared": [0, 0, Fraction(0), None]}
        ndef = 0
        for i, (S1, S2) in enumerate(pairs):
            n1 = struck_count_formula(rows, S1)
            n2 = struck_count_formula(rows, S2)
            n12 = struck_count_formula(rows, S1 + S2)
            if use_def or (struck is not None and i % 23 == 0):
                assert struck_count_def(struck, S1) == n1 and struck_count_def(struck, S2) == n2
                assert struck_count_def(struck, S1 + S2) == n12, (rows, S1, S2)
                ndef += 1
            key = "shared" if shares(rows, S1, S2) else "free"
            res[key][0] += 1
            if n1 * n2 > 0:
                r = Fraction(n12 * P, n1 * n2)
                if r > 1:
                    res[key][1] += 1
                if r > res[key][2]:
                    res[key][2], res[key][3] = r, (S1, S2)
            else:
                assert n12 == 0
        for key in ("free", "shared"):
            tot[key][0] += res[key][0]
            tot[key][1] += res[key][1]
            tot[key][2] = max(tot[key][2], res[key][2])
        print(f"rows {rows}: pairs {len(pairs)}, by the definition {ndef}; no shared phase {res['free'][0]}, above the"
              f" product {res['free'][1]}, largest {float(res['free'][2]):.4f} at {res['free'][3]}; shared phase"
              f" {res['shared'][0]}, above {res['shared'][1]}, largest {float(res['shared'][2]):.3f} at {res['shared'][3]}"
              f" [{time.time() - T0:.0f}s]")
    print(f"total: no shared phase {tot['free'][0]} pairs, {tot['free'][1]} above the product, largest"
          f" {float(tot['free'][2]):.4f}; shared phase {tot['shared'][0]} pairs, {tot['shared'][1]} above, largest"
          f" {float(tot['shared'][2]):.3f}")


# ---------------------------------------------------------------- E and test 3
def part_e(q, verbose=True):
    rows = [p for p in PR if p <= q]
    n = len(rows)
    P = math.prod(rows)
    m = np.zeros(P, dtype=np.uint16)
    for i, p in enumerate(rows):
        m[u(p)::p] |= np.uint16(1 << (2 * i))            # class +u: p | 6c - 1
        m[(-u(p)) % p::p] |= np.uint16(1 << (2 * i + 1))  # class -u: p | 6c + 1
    idx = np.arange(P, dtype=np.int64)
    nxt = np.where(m == 0, idx, P)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1] - idx   # struck columns from x on (column 0 = column P is open)
    del idx
    F = int(nxt.max()) + 1
    sel = np.flatnonzero(nxt >= 1)
    d = math.prod(1 - 2 / p for p in rows)
    print(f"== machine 5..{q}: P={P} F={F} d={d:.6f} ==")
    out = {}
    rs_exc, ph0_exc, ch_exc_up, ch_exc_dn, joint_exc, e_exc = [], [], [], [], [], []
    ratios = []
    table = []
    for L in range(1, F):
        sel = sel[nxt[sel] >= L]
        NL = len(sel)
        vals = m[(sel + L) % P]
        hst = np.bincount(vals, minlength=1 << (2 * n)).astype(np.int64)
        pat = np.arange(1 << (2 * n))
        hL = hst[0] / NL
        low = [i for i, p in enumerate(rows) if p <= 3 * L + 1]
        up = [i for i, p in enumerate(rows) if p > 3 * L + 1]
        lowmask = sum(3 << (2 * i) for i in low)
        piL = int(hst[(pat & lowmask) == 0].sum()) / NL
        d_up = math.prod(1 - 2 / rows[i] for i in up)
        d_low = math.prod(1 - 2 / rows[i] for i in low)
        if hL < d_up * piL * (1 - 1e-12):
            e_exc.append(L)
        if piL < d_low * (1 - 1e-12):
            joint_exc.append(L)
        ratios.append((L, d_up * piL / hL, piL / d_low, len(up)))
        row_r = []
        for i, p in enumerate(rows):
            a = a_of(p)
            sp = int(hst[(pat >> (2 * i)) & 1 == 1].sum())
            sm = int(hst[(pat >> (2 * i + 1)) & 1 == 1].sum())
            r = (sp + sm) / NL * p / 2
            row_r.append((r, p * sp / NL, p * sm / NL))
            if (sp + sm) * p > 2 * NL:
                rs_exc.append((L, p, round(r, 4), NL))
            if L < a and sp * p > NL:
                ph0_exc.append((L, p, "+"))
            if L < p - a and sm * p > NL:
                ph0_exc.append((L, p, "-"))
        table.append((L, NL, hL, row_r))
        # the chain over the low rows, both orders
        for order, store in ((list(range(n)), ch_exc_up), (list(range(n))[::-1], ch_exc_dn)):
            mask = 0
            for i in order:
                base = int(hst[(pat & mask) == 0].sum())
                mask |= 3 << (2 * i)
                keep = int(hst[(pat & mask) == 0].sum())
                if base == 0:
                    break
                f = keep / base / (1 - 2 / rows[i])
                if keep * rows[i] < base * (rows[i] - 2):
                    store.append((L, rows[i], round(f, 4), base, "low" if i in low else "HIGH"))
    if verbose:
        print("L  N(L)  h/d  | r_p(L) by row " + " ".join(f"{p:>6d}" for p in rows))
        for L, NL, hL, row_r in table:
            print(f"{L:2d} {NL:9d} {hL / d:6.3f} | " + " ".join(f"{r[0]:6.3f}" for r in row_r))
        print("by tooth (share of the tooth times p; + is the class +u, the row also strikes a_p before; - the class -u,"
              " p - a_p before):")
        for L, NL, hL, row_r in table:
            print(f"{L:2d} | " + " ".join(f"{r[1]:5.2f}/{r[2]:5.2f}" for r in row_r))
    print("a_p by row:", {p: a_of(p) for p in rows})
    print(f"E: h(L) >= d_up pi_L exceptions {len(e_exc)}; bound / h(L) at the lengths with a row above 3L+1: "
          + ", ".join(f"L={L}: {r:.3f}" for L, r, _, k in ratios if k > 0))
    r2 = [r for r in ratios if r[0] >= 2]
    print(f"   pi_L / prod over p<=3L+1 of (1-2/p), L >= 2: least {min(r[2] for r in r2):.4f} at L="
          f"{min(r2, key=lambda r: r[2])[0]}; exceptions {len(joint_exc)}")
    print("   by L: " + " ".join(f"{r[2]:.3f}" for r in ratios))
    print(f"PH0 exceptions {len(ph0_exc)} {ph0_exc[:5]}")
    print(f"RS exceptions (L, row, r, N(L)): {len(rs_exc)} of {(F - 1) * n} cells: {rs_exc}")
    print(f"CH exceptions, rows increasing: {len(ch_exc_up)}: {ch_exc_up}")
    print(f"CH exceptions, rows decreasing: {len(ch_exc_dn)}: {ch_exc_dn}")
    print(f"[{time.time() - T0:.0f}s]")
    return out


# ---------------------------------------------------------------- V: the second moment
def var_exact(q):
    rows = [p for p in s49_primes(q) if p >= 5]
    d = Fraction(1)
    for p in rows:
        d *= Fraction(p - 2, p)
    tot = q * d - q * q * d * d
    for dl in range(1, q):
        pr = Fraction(1)
        for p in rows:
            if dl % p == 0:
                nu = 2
            elif (3 * dl - 1) % p == 0 or (3 * dl + 1) % p == 0:
                nu = 3
            else:
                nu = 4
            pr *= Fraction(p - nu, p)
        tot += 2 * (q - dl) * pr
    return d, tot


def s49_primes(n):
    sv = np.ones(n + 1, dtype=bool)
    sv[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sv[i]:
            sv[i * i::i] = False
    return [int(x) for x in np.flatnonzero(sv)]


def part_v_gates():
    print("== gates of the second moment ==")
    for q in (7, 11, 13, 17, 19):                    # the pair law against the sieve
        rows = [p for p in PR if p <= q]
        P = math.prod(rows)
        struck = np.zeros(P, dtype=bool)
        for p in rows:
            struck[u(p)::p] = True
            struck[(-u(p)) % p::p] = True
        op = ~struck
        for dl in range(1, 3 * q + 1):
            cnt = int((op & np.roll(op, -dl)).sum())
            pred = 1
            for p in rows:
                nu = 2 if dl % p == 0 else (3 if ((3 * dl - 1) % p == 0 or (3 * dl + 1) % p == 0) else 4)
                pred *= p - nu
            assert cnt == pred, (q, dl)
    print("pair law against the sieve, q = 7..19, delta = 1..3q: 0 differences")
    for q in (7, 11, 13, 17, 19, 23):                # Var X against the window counts
        rows = [p for p in PR if p <= q]
        P = math.prod(rows)
        struck = np.zeros(P, dtype=bool)
        for p in rows:
            struck[u(p)::p] = True
            struck[(-u(p)) % p::p] = True
        op = (~struck).astype(np.int64)
        cs = np.concatenate(([0], np.cumsum(np.concatenate((op, op[:q])))))
        X = cs[q:q + P] - cs[:P]
        s1, s2 = int(X.sum()), int((X * X).sum())
        var_def = Fraction(s2, P) - Fraction(s1, P) ** 2
        d, var_f = var_exact(q)
        zero = int((X == 0).sum())
        assert var_def == var_f, q
        mu = q * d
        print(f"q={q}: Var X = {float(var_f):.6f} both routes; q d = {float(mu):.4f}; Var/(qd)^2 = {float(var_f / mu ** 2):.4f};"
              f" N(q)/P = {zero / P:.6f}")


def part_v(Q):
    part_v_gates()
    print(f"== second moment of the first lap, every prime q <= {Q} ==")
    sv = np.ones(Q + 1, dtype=bool)
    sv[:2] = False
    for i in range(2, int(Q ** 0.5) + 1):
        if sv[i]:
            sv[i * i::i] = False
    primes = np.flatnonzero(sv)
    primes = primes[primes >= 5]
    A = np.ones(Q + 1)
    for p in primes:
        p = int(p)
        f0 = (p - 2) / (p - 4)
        f1 = (p - 3) / (p - 4)
        a = a_of(p)
        A[p::p] *= f0
        A[a + p::p] *= f1
        A[2 * p - a::p] *= f1
    print(f"static factors done [{time.time() - T0:.0f}s]")
    m0 = float(A[1:].mean())
    dl = np.arange(Q + 1, dtype=np.float64)
    C0 = np.cumsum(A - m0)
    C0 -= C0[0]                                       # C0[n] = sum over delta = 1..n of (A - m0)
    C1 = np.cumsum((A - m0) * dl)
    C1 -= C1[0]
    del dl
    exact = {}
    for q in s49_primes(97):
        if q >= 5:
            exact[q] = var_exact(q)
    D0 = D1 = 0.0
    beta = 1.0
    d = 1.0
    theta = 0.0
    Cq = 1.0
    ln6 = 0.0
    rec = []
    last_fail = last_fail_pz = last_fail_crude = None
    first_ok = None
    fail_list = []
    min_margin = min_margin_crude = 1.0
    fails_after_first_ok = 0
    tpos = []
    worst_gate = 0.0
    marks = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 97, 199, 499, 997, 1999, 4999, 9973, 19997, 49999,
             99991, 199999, 499979, 999983, 1999993, 4999999, 9999991}
    for p in primes:
        p = int(p)
        a = a_of(p)
        f1 = (p - 3) / (p - 4)
        for x in (a, p - a):
            old = A[x]
            new = old * f1
            A[x] = new
            D0 += new - old
            D1 += x * (new - old)
        beta *= p * (p - 4) / ((p - 2) * (p - 2))
        d *= 1 - 2 / p
        theta += math.log(p)
        Cq *= 1 + 4 / (p * p)
        n = p - 1
        T = beta * (p * (C0[n] + D0) - (C1[n] + D1)) + (beta * m0 - 1) * (p * n / 2)
        V = p * d * (1 - d) + 2 * d * d * T
        mu = p * d
        if p in exact:
            de, ve = exact[p]
            worst_gate = max(worst_gate, abs(V - float(ve)) / max(float(ve), 1.0), abs(d - float(de)))
        cheb = V / (mu * mu)
        pz = V / (V + mu * mu)
        crude = (Cq - d * d) / (p * d * d)
        k = window(p) // p
        if k < 1:
            continue
        rho = math.exp(-theta / k)
        if cheb > rho:
            last_fail = p
            fail_list.append(p)
        if p >= 7993:
            min_margin = min(min_margin, (rho - cheb) / rho)
        if p > 5244203:
            min_margin_crude = min(min_margin_crude, (rho - crude) / rho)
        if cheb > rho:
            if first_ok is not None:
                fails_after_first_ok += 1
        elif first_ok is None and p >= 17:
            first_ok = p
        if pz > rho:
            last_fail_pz = p
        if crude > rho:
            last_fail_crude = p
        if T > 0 and p > 11:
            tpos.append(p)
        if p in marks or p == int(primes[-1]):
            rec.append((p, d, mu, T / p, V / mu, cheb, pz, crude, rho, (1 - d) ** p))
    print(f"gate against exact fractions, primes 5..97: largest relative difference {worst_gate:.2e}")
    print("q  d  qd  T/q  Var/(qd)  Var/(qd)^2  Var/(Var+(qd)^2)  proved (C-d^2)/(q d^2)  rho  (1-d)^q")
    for r in rec:
        print(f"{r[0]:8d} {r[1]:.6f} {r[2]:10.3f} {r[3]:9.3f} {r[4]:.4f} {r[5]:.3e} {r[6]:.3e} {r[7]:.3e} {r[8]:.3e} {r[9]:.3e}")
    print(f"T(q) > 0 at primes above 11: {len(tpos)} {tpos[:20]}")
    print(f"last prime with Var/(qd)^2 > rho: {last_fail}; with Var/(Var+(qd)^2) > rho: {last_fail_pz};"
          f" with the proved bound (C_q - d^2)/(q d^2) > rho: {last_fail_crude}; C_q at the end {Cq:.6f}")
    print(f"primes 7..7963 with the bound above rho: {len(fail_list)}; of them in 31..7963: {sum(1 for x in fail_list if x >= 31)};"
          f" the primes above 7860 among them: {[x for x in fail_list if x > 7860]}")
    print(f"least (rho - bound)/rho over the primes 7993..{int(primes[-1])}: {min_margin:.4f}; the same for the proved bound"
          f" above 5244203: {min_margin_crude:.5f}")
    print(f"first prime >= 17 with Var/(qd)^2 <= rho: {first_ok}; primes above it with the bound above rho:"
          f" {fails_after_first_ok}")
    print(f"[{time.time() - T0:.0f}s]")
    return last_fail


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "AB":
        part_ab(sys.argv[2])
    elif part == "D":
        part_d()
    elif part == "E":
        part_e(int(sys.argv[2]), verbose=len(sys.argv) < 4)
    elif part == "V":
        part_v(int(sys.argv[2]))
