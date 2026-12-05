"""Session 60, line S: every class of the low rows, two teeth (run from work/S).

Parts:
  GFLOW                 (a) GF of the low machine alone (row 5; rows 5, 7) at the tilts z = 1 - delta, L = 1..200, exact
  CLASS <q> <y> [i0 i1] the chain of every class f (phase tuple of the rows 5..y), classes i0..i1-1; saves
                        work/S/s60_class_<q>_<y>_<i>.json (per column: alive, the four chain sums)
  RUNS <q>              N(L) over the period by the struck runs, L = 1..W, against P (1 - d)^L
  REPORT <q> <y>        (b) per-column split, (c) F3, from the saved classes and the runs
  PEEL <q> <y> [i0 i1]  (b) the R1 peel, top first and bottom first, every prefix of every class
"""
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))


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


def rows_of(q):
    return [p for p in primes_small(q) if p >= 5]


def classes_of(low):
    return list(itertools.product(*[range(p) for p in low]))


# ---------------------------------------------------------------- (a)
def part_gflow():
    lows = {"5": [5], "5,7": [5, 7]}
    print("== GFLOW: GF of the low machine alone, two teeth, window 1..L, exact ==")
    for name, low in lows.items():
        Pl = math.prod(low)
        dl = Fraction(1)
        for p in low:
            dl *= Fraction(p - 2, p)
        # X_f(L) for every phase tuple, L = 0..200
        tuples = classes_of(low)
        Xs = np.zeros((len(tuples), 201), dtype=np.int64)
        for t, f in enumerate(tuples):
            x = 0
            for L in range(1, 201):
                n = L
                if not any(struck_by(p, n + fp) for p, fp in zip(low, f)):
                    x += 1
                Xs[t, L] = x
        tilts = {}
        for q in (19, 23, 29):
            free = [p for p in rows_of(q) if p > low[-1]]
            delta = Fraction(1)
            for p in free:
                delta *= Fraction(p - 2, p)
            tilts[f"1-delta(5..{q})"] = 1 - delta
        grid = {f"z={k}/100": Fraction(k, 100) for k in range(0, 101)}
        for tname, z in list(tilts.items()) + [("grid", None)]:
            zs = [z] if z is not None else list(grid.values())
            worst = None
            exc = []
            for zz in zs:
                w = 1 - dl + dl * zz
                for L in range(1, 201):
                    lhs = sum(zz ** int(Xs[t, L]) for t in range(len(tuples))) / Pl
                    rhs = w ** L
                    if lhs > rhs:
                        exc.append((float(zz), L))
                    if 0 < zz < 1 and lhs > 0:
                        sl = L * math.log(float(w)) - math.log(float(lhs)) if float(lhs) > 0 else math.inf
                        if worst is None or (L > 1 and sl < worst[0]):
                            worst = (sl, float(zz), L) if L > 1 else worst
            line = f"  low {name}, {tname}: exceptions {len(exc)}"
            if exc:
                line += f" (first {exc[:5]})"
            if z is not None:
                w = 1 - dl + dl * z
                sls = []
                for L in (1, 2, 5, 10, 20, 50, 100, 200):
                    lhs = sum(z ** int(Xs[t, L]) for t in range(len(tuples))) / Pl
                    sls.append(f"L={L}: {L * math.log(float(w)) - math.log(float(lhs)):.4f}")
                line += f"; z = {float(z):.6f}; slack ln((1-d+dz)^L / E z^X): " + ", ".join(sls)
            elif worst:
                line += f"; least slack at L >= 2 over the grid {worst[0]:.6f} (z = {worst[1]}, L = {worst[2]})"
            print(line)
    print(f"  {stamp()}")


# ---------------------------------------------------------------- the chain of a class
def cover_chain_class(q, y, f, Lmax, chunk=2_000_000):
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    free = [p for p in rows if p > y]
    fixed = [n for n in range(1, Lmax + 1) if not any(struck_by(p, n + fp) for p, fp in zip(low, f))]
    nf = len(fixed)
    h = [pow(3, -1, p) for p in free]
    ntot = math.prod(free)
    strides = [math.prod(free[j + 1:]) for j in range(len(free))]
    pf = np.array(free, dtype=np.float64)
    ln_ind = np.log1p(-2 / pf)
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
    return dict(low=low, free=free, f=list(f), fixed=fixed, alive=alive.tolist(), S=S.tolist(), ntot=ntot,
                delta=delta)


def cpath(q, y, i):
    return os.path.join(HERE, f"s60_class_{q}_{y}_{i}.json")


def part_class(q, y, i0, i1):
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    cls = classes_of(low)
    i1 = min(i1, len(cls))
    print(f"== CLASS: machine 5..{q}, low rows {low}, classes {i0}..{i1 - 1} of {len(cls)} ==")
    for i in range(i0, i1):
        if os.path.exists(cpath(q, y, i)):
            continue
        res = cover_chain_class(q, y, cls[i], W2(q))
        json.dump(res, open(cpath(q, y, i), "w"))
        nl = next((k for k, a in enumerate(res["alive"]) if a == 0), None)
        print(f"  class {i} {cls[i]}: fixed columns to W {len(res['fixed'])}, empty after column index {nl}; "
              f"{stamp()}", flush=True)


# ---------------------------------------------------------------- runs over the period
def runs_N(q):
    rows = rows_of(q)
    P = math.prod(rows)
    Wq = W2(q)
    chunk = 50_000_000
    opens = []
    for a in range(0, P, chunk):
        n = np.arange(a, min(P, a + chunk), dtype=np.int64)
        st = np.zeros(n.size, dtype=bool)
        for p in rows:
            st |= ((6 * n - 1) % p == 0) | ((6 * n + 1) % p == 0)
        opens.append(n[~st])
        del n, st
    op = np.concatenate(opens)
    del opens
    gaps = np.diff(np.concatenate([op, [op[0] + P]]))
    R = gaps - 1
    del gaps, op
    hist = np.bincount(R)
    N = {}
    for L in range(1, Wq + 1):
        ks = np.arange(L, hist.size)
        N[L] = int(((ks - L + 1) * hist[L:]).sum()) if ks.size else 0
    return P, N


def part_runs(q):
    rows = rows_of(q)
    d = math.prod(1 - 2 / p for p in rows)
    P, N = runs_N(q)
    Wq = W2(q)
    json.dump(dict(P=P, N=N), open(os.path.join(HERE, f"s60_runs_{q}.json"), "w"))
    above = [L for L in range(1, Wq + 1) if N[L] > P * (1 - d) ** L]
    print(f"== RUNS: machine 5..{q}, period {P:,}, d = {d:.6f}, W = {Wq} ==")
    print(f"  lengths with N(L) > P (1 - d)^L: {above}")
    print(f"  first L with N(L) = 0: {next((L for L in range(1, Wq + 1) if N[L] == 0), None)}")
    for L in above[:10] + ([q] if q not in above else []):
        print(f"    L = {L}: N = {N[L]}, P (1 - d)^L = {P * (1 - d) ** L:.2f}, ln ratio "
              f"{math.log(N[L] / (P * (1 - d) ** L)) if N[L] else -math.inf:.4f}")
    print(f"  {stamp()}")


# ---------------------------------------------------------------- report
def load_classes(q, y):
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    cls = classes_of(low)
    out = []
    for i in range(len(cls)):
        out.append(json.load(open(cpath(q, y, i))))
    return out


def part_report(q, y):
    rows = rows_of(q)
    d = math.prod(1 - 2 / p for p in rows)
    Wq = W2(q)
    cl = load_classes(q, y)
    low = cl[0]["low"]
    Pl = math.prod(low)
    delta = cl[0]["delta"]
    ntot = cl[0]["ntot"]
    dl = math.prod(1 - 2 / p for p in low)
    runs = json.load(open(os.path.join(HERE, f"s60_runs_{q}.json")))
    P = runs["P"]
    N = {int(k): v for k, v in runs["N"].items()}
    print(f"== REPORT: machine 5..{q}, y = {y}, {len(cl)} classes, delta = {delta:.6f}, d_low = {dl:.6f}, "
          f"d = {d:.6f}, W = {Wq} ==")
    # per class: exact_f(L) and C_f(L) for every L = 0..W
    ex = np.zeros((len(cl), Wq + 1))
    Cf = np.zeros((len(cl), Wq + 1), dtype=np.int64)
    for k, c in enumerate(cl):
        fx = c["fixed"]
        al = c["alive"]
        j = 0
        for L in range(0, Wq + 1):
            while j < len(fx) and fx[j] <= L:
                j += 1
            Cf[k, L] = j
            ex[k, L] = al[j] / ntot
    # gate: the class average against the runs
    diffs = 0
    for L in range(1, Wq + 1):
        tot = int(round(sum(ex[k, L] * ntot for k in range(len(cl)))))
        if tot != N[L]:
            diffs += 1
    print(f"  gate: sum over the classes of the covering against N(L) by the runs, L = 1..W: differences {diffs}")
    # (b) per-column split
    nb_ru = nb_sf = ninf = ncol = nmu = 0
    exc_ru, exc_sf, exc_mu = [], [], []
    for k, c in enumerate(cl):
        al = c["alive"]
        for i, col in enumerate(c["fixed"]):
            if al[i] == 0:
                break
            mus = [delta] + [s / al[i] for s in c["S"][i]]
            ncol += 1
            if mus[4] < delta - 1e-12:
                nmu += 1
                exc_mu.append((mus[4] / delta, k, c["f"], col, i + 1))
            lg = [math.log1p(-m) if m < 1 else -math.inf for m in mus]
            R = lg[1] - lg[0]
            U = lg[2] - lg[1]
            if not all(math.isfinite(v) for v in lg):
                ninf += 1
                if math.isfinite(lg[2]) and R + U > 1e-12:
                    nb_ru += 1
                    exc_ru.append((R + U, k, c["f"], col, i + 1, mus))
                continue
            SFp = lg[4] - lg[3]
            if R + U > 1e-12:
                nb_ru += 1
                exc_ru.append((R + U, k, c["f"], col, i + 1, mus))
            if SFp > -U + 1e-12:
                nb_sf += 1
                exc_sf.append((SFp + U, k, c["f"], col, i + 1, mus))
    print(f"  (b) columns with a start left before them: {ncol}; mu_i < delta at {nmu} "
          f"(least mu/delta {min(exc_mu)[0]:.4f} at class {min(exc_mu)[2]}, column {min(exc_mu)[3]})" if exc_mu
          else f"  (b) columns with a start left before them: {ncol}; mu_i < delta at 0")
    print(f"      columns where a chain miss reaches 1 (SFc, SFp not finite): {ninf}")
    print(f"      R_i + U_i > 0 at {nb_ru} columns; SFp_i > -U_i at {nb_sf} columns")
    for name, ex_ in (("R_i + U_i > 0", exc_ru), ("SFp_i > -U_i", exc_sf)):
        for e in sorted(ex_, reverse=True)[:6]:
            k = e[1]
            c = cl[k]
            print(f"      {name}: excess {e[0]:.4f}, class {e[2]}, column {e[3]} (i = {e[4]}), earlier fixed "
                  f"columns {c['fixed'][:e[4] - 1]}, mu chain " + ", ".join(f"{m:.4f}" for m in e[5]))
    # by column index: in which i do the exceptions sit
    if exc_ru:
        print(f"      R_i + U_i > 0 by i: {sorted(collections_count([e[4] for e in exc_ru]).items())}")
    if exc_sf:
        print(f"      SFp_i > -U_i by i: {sorted(collections_count([e[4] for e in exc_sf]).items())}")
    # (c) F3
    print(f"  (c) per L: largest and least D_f over the classes with a start left; the class average; F3 slack")
    print("      L    classes  max D_f   (class)        min D_f   N(L)/P avg exact   E_f(1-delta)^C   (1-d)^L     "
          "F3 slack   twin slack")
    Dmax_all = -math.inf
    worst = None
    f3min = None
    for L in range(1, Wq + 1):
        live = [k for k in range(len(cl)) if ex[k, L] > 0]
        indep = np.array([(1 - delta) ** Cf[k, L] for k in range(len(cl))])
        avg_ex = ex[:, L].mean()
        avg_ind = indep.mean()
        f3 = L * math.log1p(-d) - math.log(avg_ind)
        tw = L * math.log1p(-d) - math.log(avg_ex) if avg_ex > 0 else math.inf
        if L >= q and (f3min is None or f3 < f3min[0]):
            f3min = (f3, L)
        if live:
            Ds = [(math.log(ex[k, L]) - Cf[k, L] * math.log1p(-delta), k) for k in live]
            mx = max(Ds)
            mn = min(Ds)
            if L >= q and mx[0] > Dmax_all:
                Dmax_all = mx[0]
                worst = (mx[0], L, cl[mx[1]]["f"], int(Cf[mx[1], L]))
        else:
            mx = mn = (math.nan, -1)
        if L <= 4 or L % 5 == 0 or L in (q, q + 1) or (live and mx[0] > 0) or L == Wq:
            fstr = str(cl[mx[1]]["f"]) if mx[1] >= 0 else "-"
            print(f"      {L:3d} {len(live):6d}  {mx[0]:8.4f}  {fstr:14s} {mn[0]:8.4f}   {avg_ex:.4e}         "
                  f"{avg_ind:.4e}       {(1 - d) ** L:.4e}  {f3:8.4f}  {tw:8.4f}")
    print(f"      L >= q: largest D_f {worst[0]:.4f} at L = {worst[1]}, class {worst[2]} (C = {worst[3]})" if worst
          else "      L >= q: no class with a start left")
    print(f"      least F3 slack at L >= q: {f3min[0]:.4f} (L = {f3min[1]})")
    pos = [(L, k) for L in range(1, Wq + 1) for k in range(len(cl))
           if ex[k, L] > 0 and math.log(ex[k, L]) - Cf[k, L] * math.log1p(-delta) > 1e-12]
    Ls = sorted({L for L, _ in pos})
    print(f"      cells (L, class) with D_f > 0: {len(pos)}, at the lengths {Ls[:40]}")
    above = [L for L in range(1, Wq + 1) if N[L] > P * (1 - d) ** L]
    for L in above:
        cls_pos = [cl[k]["f"] for (LL, k) in pos if LL == L]
        print(f"      L = {L} (N(L) > P (1 - d)^L): classes with D_f > 0: {len(cls_pos)} {cls_pos[:8]}")
    print(f"  {stamp()}")


def collections_count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


# ---------------------------------------------------------------- the R1 peel
def peel_class(q, y, f, order_desc, prefixes_max=None, state_cap=3_000_000, order=None):
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    free = list(order) if order else sorted([p for p in rows if p > y], reverse=order_desc)
    fixed = [n for n in range(1, W2(q) + 1) if not any(struck_by(p, n + fp) for p, fp in zip(low, f))]
    out = []
    for i in range(1, len(fixed) + 1):
        if prefixes_max and i > prefixes_max:
            break
        cols = fixed[:i]
        ycol = cols[-1]
        Spre = cols[:-1]
        nb = len(Spre)
        full = (1 << nb) - 1
        # masks: for row j and phase u (the classes u, u + h), the prefix columns struck, and whether y is struck
        masks = []
        for p in free:
            hh = pow(3, -1, p)
            mj = []
            for u in range(p):
                cl2 = {u, (u + hh) % p}
                m = 0
                for b, cc in enumerate(Spre):
                    if cc % p in cl2:
                        m |= 1 << b
                mj.append((m, (ycol % p) in cl2))
            masks.append(mj)
        m_rows = len(free)
        dprime = [1.0] * (m_rows + 1)
        for j in range(m_rows - 1, -1, -1):
            dprime[j] = dprime[j + 1] * (1 - 2 / free[j])
        cmemo = {}

        def cS(j, S):
            if S == 0:
                return 1.0
            if j == m_rows:
                return 0.0
            key = (j, S)
            v = cmemo.get(key)
            if v is not None:
                return v
            p = free[j]
            v = sum(cS(j + 1, S & ~mj) for mj, _ in masks[j]) / p
            cmemo[key] = v
            return v

        # c over the columns S plus y: y as bit nb
        def cSy(j, S, yin):
            # probability rows j.. strike every column of S and (if yin) y
            if S == 0 and not yin:
                return 1.0
            if j == m_rows:
                return 0.0
            key = (j, S, yin)
            v = cmemo.get(key)
            if v is not None:
                return v
            p = free[j]
            v = sum(cSy(j + 1, S & ~mj, yin and not hy) for mj, hy in masks[j]) / p
            cmemo[key] = v
            return v

        vmemo = {}
        negnodes = [0]
        nodes = [0]

        def vec(j, S):
            # the row terms A_j .. A_m of Delta_j(S)
            if j == m_rows:
                return []
            key = (j, S)
            v = vmemo.get(key)
            if v is not None:
                return v
            p = free[j]
            cj = cSy(j, S, False)
            on = sum(cSy(j + 1, S & ~mj, False) for mj, hy in masks[j] if hy)
            tau = dprime[j + 1] * (2 / p * cj - on / p)
            nodes[0] += 1
            if tau < -1e-15:
                negnodes[0] += 1
            acc = [0.0] * (m_rows - j - 1)
            for mj, hy in masks[j]:
                if not hy:
                    sub = vec(j + 1, S & ~mj)
                    for t in range(len(sub)):
                        acc[t] += sub[t] / p
            v = [tau] + acc
            vmemo[key] = v
            return v

        A = vec(0, full)
        Delta = cSy(0, full, False) * cSy(0, 0, True) - cSy(0, full, True)
        cS0 = cSy(0, full, False)
        out.append(dict(i=i, col=ycol, A=A, Delta=Delta, sumA=sum(A), cS=cS0, nodes=nodes[0], neg=negnodes[0],
                        states=len(cmemo) + len(vmemo)))
        if cS0 == 0:
            break
        if len(cmemo) + len(vmemo) > state_cap:
            out.append(dict(i=i, capped=True))
            break
    return dict(free=free, f=list(f), out=out)


def part_peel(q, y, i0, i1):
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    cls = classes_of(low)
    i1 = min(i1, len(cls))
    print(f"== PEEL: machine 5..{q}, y = {y}, classes {i0}..{i1 - 1} of {len(cls)}; Delta = sum of the row terms ==")
    for desc in (True, False):
        tag = "top first" if desc else "bottom first"
        tot = good = nonneg_cols = badA = maxerr = 0
        allneg_rows = {}
        ex_list = []
        for k in range(i0, i1):
            path = os.path.join(HERE, f"s60_peel_{q}_{y}_{k}_{'top' if desc else 'bot'}.json")
            if os.path.exists(path):
                res = json.load(open(path))
            else:
                res = peel_class(q, y, cls[k], desc)
                json.dump(res, open(path, "w"))
            for o in res["out"]:
                if o.get("capped"):
                    print(f"  class {cls[k]} capped at prefix {o['i']}")
                    continue
                if o["cS"] == 0:
                    continue
                tot += 1
                maxerr = max(maxerr, abs(o["Delta"] - o["sumA"]) / max(o["cS"], 1e-300))
                if o["Delta"] >= -1e-15:
                    nonneg_cols += 1
                    if all(a >= -1e-15 for a in o["A"]):
                        good += 1
                    else:
                        badA += 1
                        ex_list.append((k, o["col"], o["i"], [round(a / o["cS"], 5) for a in o["A"]]))
                for r, a in zip(res["free"], o["A"]):
                    if a < -1e-15:
                        allneg_rows[r] = allneg_rows.get(r, 0) + 1
        print(f"  {tag}: prefixes {tot}; |Delta - sum A| / c(S) at most {maxerr:.2e}; Delta >= 0 at {nonneg_cols}; "
              f"of these, every aggregated row term >= 0 at {good}, some row term < 0 at {badA}")
        print(f"    negative aggregated row terms by row: {dict(sorted(allneg_rows.items()))}")
        for e in ex_list[:6]:
            print(f"    class {cls[e[0]]}, column {e[1]} (i = {e[2]}): A_j / c(S) = {e[3]}")
    print(f"  {stamp()}")


def part_orders(q, y):
    """Every order of the free rows: at each prefix with Delta >= 0, the orders with every row term >= 0."""
    rows = rows_of(q)
    low = [p for p in rows if p <= y]
    free = [p for p in rows if p > y]
    cls = classes_of(low)
    orders = list(itertools.permutations(free))
    print(f"== ORDERS: machine 5..{q}, y = {y}, {len(cls)} classes, {len(orders)} orders of the free rows ==")
    good = {}  # (class, i) -> set of order indices with every row term >= 0
    neg = set()
    for oi, od in enumerate(orders):
        for k, f in enumerate(cls):
            res = peel_class(q, y, f, True, order=od)
            for o in res["out"]:
                if o.get("capped") or o["cS"] == 0:
                    continue
                key = (k, o["i"])
                if o["Delta"] < -1e-15:
                    neg.add(key)
                    continue
                good.setdefault(key, set())
                if all(a >= -1e-15 for a in o["A"]):
                    good[key].add(oi)
    keys = sorted(good)
    some = [kk for kk in keys if good[kk]]
    none_ = [kk for kk in keys if not good[kk]]
    common = set(range(len(orders)))
    for kk in keys:
        common &= good[kk]
    print(f"  prefixes with Delta >= 0: {len(keys)}; with Delta < 0 (mu_i < delta): {len(neg)}")
    print(f"  prefixes where some order has every row term >= 0: {len(some)}; where no order has: {len(none_)}")
    print(f"  orders good at every prefix with Delta >= 0: {len(common)} {[orders[o] for o in sorted(common)][:5]}")
    best = max(range(len(orders)), key=lambda o: sum(1 for kk in keys if o in good[kk]))
    print(f"  best single order {orders[best]}: good at {sum(1 for kk in keys if best in good[kk])} of {len(keys)}")
    for kk in none_[:8]:
        print(f"    no order: class {cls[kk[0]]}, i = {kk[1]}")
    print(f"  {stamp()}")


if __name__ == "__main__":
    if sys.argv[1] == "ORDERS":
        part_orders(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    part = sys.argv[1]
    if part == "GFLOW":
        part_gflow()
    elif part == "CLASS":
        q, y = int(sys.argv[2]), int(sys.argv[3])
        i0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        i1 = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
        part_class(q, y, i0, i1)
    elif part == "RUNS":
        part_runs(int(sys.argv[2]))
    elif part == "REPORT":
        part_report(int(sys.argv[2]), int(sys.argv[3]))
    elif part == "PEEL":
        q, y = int(sys.argv[2]), int(sys.argv[3])
        i0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        i1 = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
        part_peel(q, y, i0, i1)
