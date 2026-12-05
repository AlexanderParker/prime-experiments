"""Session 59, line S: the twin covering of the fixed columns at L from q to W(q) (section 6 of session 57).

Parts (run from work/S):
  TCOV <q>        the exact covering of the class of the rows up to y, every y < q, against the independent
                  covering, split R / U / SFc / SFp
  GATE <q> <y..>  the covering counted directly over the period (every start of the class), against TCOV
"""
import math
import sys
import time

import numpy as np

T0 = time.time()


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def primes_small(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return [int(x) for x in np.flatnonzero(s)]


def W2(q):
    return (q * q - q) // 6


def struck_by(p, n):
    return (6 * n - 1) % p == 0 or (6 * n + 1) % p == 0


def cover_chain(q, y, Lmax, chunk=2_000_000):
    """The chain of conditional misses on the fixed columns of the class of the rows 5..y, window 1..Lmax."""
    rows = [p for p in primes_small(q) if p >= 5]
    inph = [p for p in rows if p <= y]
    free = [p for p in rows if p > y]
    fixed = [n for n in range(1, Lmax + 1) if not any(struck_by(p, n) for p in inph)]
    nf = len(fixed)
    h = [pow(3, -1, p) for p in free]
    ntot = math.prod(free)
    strides = [math.prod(free[j + 1:]) for j in range(len(free))]
    pf = np.array(free, dtype=np.float64)
    ln_ind = np.log1p(-2 / pf)
    # the classes of the earlier fixed columns, per row, before each column
    seen_all, m_all = [], []
    sn = [np.zeros(p, dtype=bool) for p in free]
    for c in fixed:
        seen_all.append([s.copy() for s in sn])
        m_all.append(np.array([int((s | np.roll(s, -hh)).sum()) for s, hh in zip(sn, h)], dtype=np.float64))
        for j, p in enumerate(free):
            sn[j][c % p] = True
    alive = np.zeros(nf + 1)
    S = np.zeros((nf, 4))
    for a in range(0, ntot, chunk):
        ids = np.arange(a, min(ntot, a + chunk), dtype=np.int64)
        u = np.stack([((ids // strides[j]) % p).astype(np.int32) for j, p in enumerate(free)], axis=1)
        del ids
        u2 = np.stack([(u[:, j] + h[j]) % p for j, p in enumerate(free)], axis=1)
        alive[0] += u.shape[0]
        for i, c in enumerate(fixed):
            if u.shape[0] == 0:
                break
            seen = seen_all[i]
            m = m_all[i]
            rc = np.array([c % p for p in free])
            new = np.array([not seen[j][rc[j]] for j in range(len(free))])
            inR = np.stack([seen[j][u[:, j]] | seen[j][u2[:, j]] for j in range(len(free))], axis=1)
            hit = (u == rc[None, :]) | (u2 == rc[None, :])
            with np.errstate(divide="ignore", invalid="ignore"):
                ln_raise = np.where(pf - m > 2, np.log1p(-2 / np.maximum(pf - m, 1.0)), -np.inf)
            nR = new[None, :] & ~inR
            f1 = np.where(nR, ln_raise[None, :], ln_ind[None, :])
            f2 = np.where(new[None, :] & inR, 0.0, f1)
            # SFc: the rows with the class of c_i among the earlier ones: realised (forced strike or certain miss)
            old = ~new
            old_hit = np.any(hit & old[None, :], axis=1)
            f3 = np.where(old[None, :], 0.0, f2)
            miss = ~np.any(hit, axis=1)
            with np.errstate(over="ignore", invalid="ignore"):
                S[i, 0] += np.exp(f1.sum(axis=1)).sum()
                S[i, 1] += np.exp(f2.sum(axis=1)).sum()
                S[i, 2] += np.where(old_hit, 0.0, np.exp(f3.sum(axis=1))).sum()
                S[i, 3] += miss.sum()
            keep = ~miss
            u = u[keep]
            u2 = u2[keep]
            alive[i + 1] += u.shape[0]
        del u, u2
    delta = math.prod(1 - 2 / p for p in free)
    return dict(rows=rows, inph=inph, free=free, fixed=fixed, alive=alive, S=S, ntot=ntot, delta=delta)


def part_tcov(q):
    rows = [p for p in primes_small(q) if p >= 5]
    d = math.prod(1 - 2 / p for p in rows)
    Wq = W2(q)
    print(f"== TCOV: machine 5..{q}, d = {d:.8f}, W = {Wq}; classes of the rows up to y, window 1..L, "
          f"L = {q}..{Wq} ==")
    cells = []
    for y in rows[:-1]:
        res = cover_chain(q, y, Wq)
        fixed, alive, S, ntot, delta = res["fixed"], res["alive"], res["S"], res["ntot"], res["delta"]
        cost = sum(math.log(p) for p in res["inph"])
        lnP = [0.0] * 5
        acc = {}
        below = []
        for i, c in enumerate(fixed):
            if alive[i] == 0:
                break
            mus = [delta] + list(S[i] / alive[i])
            if alive[i + 1] > 0 or i == 0:
                below.append((mus[4] / delta, c, i + 1))
            assert abs(mus[4] - (alive[i] - alive[i + 1]) / alive[i]) < 1e-12
            for j in range(5):
                lnP[j] += math.log1p(-mus[j]) if mus[j] < 1 else -math.inf
            L_next = fixed[i + 1] - 1 if i + 1 < len(fixed) else Wq
            for L in range(c, L_next + 1):
                if q <= L <= Wq:
                    acc[L] = (i + 1, list(lnP), alive[i + 1])
        # lengths before the first fixed column at or above q: C counts the fixed columns <= L
        for L in range(q, Wq + 1):
            if L in acc:
                continue
            Cn = sum(1 for c in fixed if c <= L)
            if Cn == 0:
                continue
        for L in sorted(acc):
            Cn, lp, al = acc[L]
            if al == 0:
                continue
            assert abs(math.log(al / ntot) - lp[4]) < 1e-9
            parts = [lp[j] - lp[j - 1] for j in range(1, 5)]
            D = lp[4] - lp[0]
            need = Cn * math.log1p(-delta) - L * math.log1p(-d) - cost
            cells.append(dict(y=y, L=L, C=Cn, D=D, need=need, R=parts[0], U=parts[1], SFc=parts[2],
                              SFp=parts[3], SF=lp[4] - lp[2], slack=-need - D, alive=al, ntot=ntot,
                              lnexact=lp[4], lnind=lp[0], fin=math.isfinite(parts[2])))
        nb = sum(1 for b in below if b[0] < 1 - 1e-9)
        mn = min(below) if below else None
        print(f"    columns with a start left after them: {len(below)}; columns with mu_i < delta: {nb}; "
              f"least mu_i / delta {mn[0]:.4f} at column {mn[1]} (i = {mn[2]})" if mn else "    no column")
        last = max((c for c in cells if c["y"] == y), key=lambda c: c["L"], default=None)
        fe = next((L for L in range(q, Wq + 1) if L not in acc or acc[L][2] == 0), None)
        print(f"  y = {y}: free rows {res['free']}, {ntot:,} tuples, delta = {delta:.6f}, "
              f"fixed columns to W: {len(fixed)}; first length with no start left: {fe}; {stamp()}")
        if last:
            print(f"    last cell L = {last['L']}: C = {last['C']}, D = {last['D']:.4f} (R {last['R']:.4f}, "
                  f"U {last['U']:.4f}, SF {last['SF']:.4f}), need {last['need']:.4f}, "
                  f"slack {last['slack']:.4f}")
    n = len(cells)
    tot = {k: sum(c[k] for c in cells) for k in ("R", "U", "SF", "D")}
    fin = [c for c in cells if c["fin"]]
    tot.update({k + " (finite cells)": sum(c[k] for c in fin) for k in ("SFc", "SFp")})
    absum = {k: sum(abs(c[k]) for c in cells) for k in ("R", "U", "SF")}
    print(f"  cells where the intermediate miss after SFc reaches 1 (SFc, SFp infinite, SF finite): "
          f"{len(cells) - len(fin)}")
    print(f"  cells with a start left: {n}")
    print(f"  D > 0 (exact above independent): {sum(c['D'] > 0 for c in cells)}; D = 0: "
          f"{sum(c['D'] == 0 for c in cells)}; least D {min(c['D'] for c in cells):.4f}, "
          f"largest D {max(c['D'] for c in cells):.4f}")
    w = min(cells, key=lambda c: c["slack"])
    print(f"  least slack {w['slack']:.4f} at y = {w['y']}, L = {w['L']} (C = {w['C']}, D = {w['D']:.4f}, "
          f"need {w['need']:.4f}; R {w['R']:.4f}, U {w['U']:.4f}, SFc {w['SFc']:.4f}, SFp {w['SFp']:.4f}); "
          f"cells with slack < 0: {sum(c['slack'] < 0 for c in cells)}")
    print(f"  need > 0 at {sum(c['need'] > 0 for c in cells)} cells; largest need "
          f"{max(c['need'] for c in cells):.4f}")
    print("  sums over the cells: " + ", ".join(f"{k} {v:.3f}" for k, v in tot.items()))
    allp = sum(absum.values())
    print(f"  share of |R| + |U| + |SF| carried by SF = SFc + SFp: {absum['SF'] / allp:.4f}; by U "
          f"{absum['U'] / allp:.4f}; by R {absum['R'] / allp:.4f}")
    print("  cells by sign: " + ", ".join(
        f"{k} > 0: {sum(c[k] > 0 for c in cells)}, < 0: {sum(c[k] < 0 for c in cells)}"
        for k in ("R", "U", "SF")) + "; finite cells: " + ", ".join(
        f"{k} > 0: {sum(c[k] > 0 for c in fin)}, < 0: {sum(c[k] < 0 for c in fin)}" for k in ("SFc", "SFp")))
    big = [c for c in cells if c["L"] >= q + 4]
    carr = {k: sum(1 for c in big if abs(c[k]) >= max(abs(c[j]) for j in ("R", "U", "SF")))
            for k in ("R", "U", "SF")}
    print(f"  per cell, the part that carries D (the largest negative part): " + str({k: sum(
        1 for c in cells if c[k] == min(c[j] for j in ("R", "U", "SF"))) for k in ("R", "U", "SF")}))
    print(f"  cells with L >= q + 4 by the part of largest size: {carr} (of {len(big)})")
    print("  y   L    C   D        need      R        U        SF       SFc      SFp      slack     alive")
    for c in sorted(cells, key=lambda c: c["slack"])[:10] + [max(cells, key=lambda c: (c["y"], c["L"]))]:
        print(f"  {c['y']:2d} {c['L']:4d} {c['C']:4d} {c['D']:8.4f} {c['need']:9.4f} {c['R']:8.4f} "
              f"{c['U']:8.4f} {c['SF']:8.4f} {c['SFc']:8.4f} {c['SFp']:8.4f} {c['slack']:8.4f} "
              f"{int(c['alive'])}/{c['ntot']}")
    print("  each class at its last length with a start left:")
    for yy in sorted({c["y"] for c in cells}):
        c = max((c for c in cells if c["y"] == yy), key=lambda c: c["L"])
        print(f"    y = {yy}, L = {c['L']}: C = {c['C']}, D = {c['D']:.4f} (R {c['R']:.4f}, U {c['U']:.4f}, "
              f"SF {c['SF']:.4f}), need {c['need']:.4f}, slack {c['slack']:.4f}, starts left "
              f"{int(c['alive'])} of {c['ntot']}")
    print(f"  {stamp()}")
    return cells


def part_gate(q, ys):
    rows = [p for p in primes_small(q) if p >= 5]
    P = math.prod(rows)
    Wq = W2(q)
    print(f"== GATE: machine 5..{q}, period {P:,}; the covering of the class counted over the starts ==")
    # struck[n mod P]: every column of the period
    n = np.arange(P, dtype=np.int64)
    struck = np.zeros(P, dtype=bool)
    for p in rows:
        struck |= ((6 * n - 1) % p == 0) | ((6 * n + 1) % p == 0)
    del n
    for y in ys:
        Py = math.prod(p for p in rows if p <= y)
        starts = np.arange(0, P, Py, dtype=np.int64)
        alive = np.ones(starts.size, dtype=bool)
        res = cover_chain(q, y, Wq)
        fixed, al = res["fixed"], res["alive"]
        diffs = 0
        cnt = {}
        for L in range(1, Wq + 1):
            alive &= struck[(starts + L) % P]
            cnt[L] = int(alive.sum())
        for i, c in enumerate(fixed):
            L_next = fixed[i + 1] - 1 if i + 1 < len(fixed) else Wq
            for L in range(c, L_next + 1):
                if cnt[L] != int(al[i + 1]):
                    diffs += 1
        print(f"  y = {y}: {starts.size:,} starts of the class; lengths compared {Wq - fixed[0] + 1}; "
              f"differences {diffs}; covering at W: direct {cnt[Wq]}, chain {int(al[len([c for c in fixed if c <= Wq])])}")
    print(f"  {stamp()}")


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "TCOV":
        part_tcov(int(sys.argv[2]))
    elif part == "GATE":
        part_gate(int(sys.argv[2]), [int(x) for x in sys.argv[3:]])
