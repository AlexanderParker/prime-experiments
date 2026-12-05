"""Session 16: d'(h) on rows below h (T1); the integer line (T2)."""
import json
import sys
import time

import numpy as np

WHICH = sys.argv[1]
src = open("C:/dev/clean/work/R1/session15.py", encoding="utf-8").read()
sys.argv = ["x", "none"]
exec(src[: src.index('if which == "t1":')])
sys.argv = ["x", WHICH]
which = WHICH


def solve_below(h, squares):
    r, J, F, rows, act, A, O = setup(h)
    var = []
    for k in rows:
        if k >= h:
            continue
        vs = sorted({c * c % k for c in range(1, k)}) if squares else range(k)
        for v in vs:
            if v != act[k]:
                var.append((k, v))
    n = len(var)
    idx_row = {}
    for i, (k, v) in enumerate(var):
        idx_row.setdefault(k, []).append(i)
    cons, lbs = [], []
    for (j, rj), Aj in zip(F, A):
        coef = {}
        Aset = set(Aj)
        for i, (k, v) in enumerate(var):
            if k > rj:
                continue
            hit = (v + 6 * j) % k in (0, 1, 2)
            if k in Aset and not hit:
                coef[i] = -1
            elif k not in Aset and hit:
                coef[i] = 1
        if not coef and Aj:
            continue
        cons.append(coef)
        lbs.append(1 - len(Aj))
    m = len(cons) + len(idx_row)
    M = lil_matrix((m, max(n, 1)))
    lb = np.full(m, -np.inf)
    ub = np.full(m, np.inf)
    for c, (coef, l) in enumerate(zip(cons, lbs)):
        for i, a in coef.items():
            M[c, i] = a
        lb[c] = l
    for c2, (k, ids) in enumerate(idx_row.items()):
        c = len(cons) + c2
        for i in ids:
            M[c, i] = 1
        ub[c] = 1
    if n == 0:
        return (None if O else 0), [], O
    res = milp(c=np.ones(n), constraints=LinearConstraint(M.tocsr(), lb, ub),
               integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": 600})
    if res.x is None:
        return None, None, O
    return len([i for i in range(n) if res.x[i] > 0.5]), [var[i] for i in range(n) if res.x[i] > 0.5], O


if which == "t1":
    d15 = json.load(open("C:/dev/clean/work/R1/s15_d_400.json"))
    out = {}
    for h in [q for q in P if 17 <= q <= 400]:
        dp, ch, O = solve_below(h, False)
        dq, chq, _ = solve_below(h, True)
        out[h] = {"d": d15[str(h)]["d"], "dp": dp, "dp_sq": dq,
                  "changes": [(k, h * h % k, v) for k, v in ch] if ch else None,
                  "changes_sq": [(k, h * h % k, v) for k, v in chq] if chq else None, "O": len(O)}
        print(f"h = {h}: |O| = {len(O)}; d = {out[h]['d']}; d' = {dp} {out[h]['changes']}; d'_sq = {dq} {out[h]['changes_sq']}", flush=True)
    json.dump(out, open("C:/dev/clean/work/R1/s16_dprime.json", "w"))

if which == "t2":
    N = 20000
    out = {}
    for h in [q for q in P if 17 <= q <= 400]:
        r, J, F, rows, act, A, O = setup(h)
        small = [k for k in rows if k < h]
        U = [(j, rj) for (j, rj), Aj in zip(F, A) if not any(k >= h for k in Aj)]
        full = (1 << len(U)) - 1
        mask = {}
        for k in small:
            mk = []
            for v in range(k):
                m = 0
                for b, (j, rj) in enumerate(U):
                    if (v + 6 * j) % k in (0, 1, 2):
                        m |= 1 << b
                mk.append(m)
            mask[k] = mk
        cov = []
        for n in range(2, N + 1):
            m = 0
            for k in small:
                m |= mask[k][n * n % k]
                if m == full:
                    break
            if m == full:
                cov.append(n)
        near = min(cov, key=lambda n: abs(n - h)) if cov else None
        out[h] = {"U": len(U), "count": len(cov), "nearest": near, "h_covers": h in cov, "first": cov[:15]}
        print(f"h = {h}: |U_band| = {len(U)}; covering n in [2, {N}]: {len(cov)}; h itself covers: {h in cov}; "
              f"nearest to h: {near} (delta {abs(near - h) if near else None}); first: {cov[:12]}", flush=True)
    json.dump(out, open("C:/dev/clean/work/R1/s16_line.json", "w"))
