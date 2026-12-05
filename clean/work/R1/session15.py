"""Session 15: the margin d(h) by integer programming (T1), and its mechanism (T2)."""
import json
import sys
import time

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp
from scipy.sparse import lil_matrix

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
HMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 400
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


def setup(h):
    r = run(h)
    J = (r[4] ** 2 - h * h) // 6
    F = []
    for j in range(J):
        x = h * h + 6 * j
        if frame_open_x(x):
            F.append((j, max(q for q in r[:4] if q * q <= x)))
    rows = [k for k in P if 11 <= k <= r[3]]
    act = {k: h * h % k for k in rows}
    A = [[k for k in rows if k <= rj and (act[k] + 6 * j) % k in (0, 1, 2)] for j, rj in F]
    O = [F[i][0] for i in range(len(F)) if not A[i]]
    return r, J, F, rows, act, A, O


def solve(h, squares=False, only_openings=False):
    r, J, F, rows, act, A, O = setup(h)
    var = []
    for k in rows:
        if squares:
            if k == h:
                continue
            vs = sorted({c * c % k for c in range(1, k)})
        else:
            vs = range(k)
        for v in vs:
            if v != act[k]:
                var.append((k, v))
    n = len(var)
    idx_row = {}
    for i, (k, v) in enumerate(var):
        idx_row.setdefault(k, []).append(i)
    cons_rows = []
    lbs = []
    for (j, rj), Aj in zip(F, A):
        if only_openings and Aj:
            continue
        coef = {}
        Aset = set(Aj)
        for i, (k, v) in enumerate(var):
            if k > rj:
                continue
            hit = (v + 6 * j) % k in (0, 1, 2)
            if k in Aset and not hit and not only_openings:
                coef[i] = -1
            elif k not in Aset and hit:
                coef[i] = 1
        cons_rows.append(coef)
        lbs.append(1 - (0 if only_openings else len(Aj)))
    m = len(cons_rows) + len(idx_row)
    M = lil_matrix((m, n))
    lb = np.full(m, -np.inf)
    ub = np.full(m, np.inf)
    for c, (coef, l) in enumerate(zip(cons_rows, lbs)):
        for i, a in coef.items():
            M[c, i] = a
        lb[c] = l
    for c2, (k, ids) in enumerate(idx_row.items()):
        c = len(cons_rows) + c2
        for i in ids:
            M[c, i] = 1
        ub[c] = 1
    res = milp(c=np.ones(n), constraints=LinearConstraint(M.tocsr(), lb, ub),
               integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": 600})
    if res.x is None:
        return None, None, O, res.status
    chosen = [var[i] for i in range(n) if res.x[i] > 0.5]
    return len(chosen), chosen, O, res.status


if which == "t1":
    out = {}
    t0 = time.time()
    for h in [q for q in P if 17 <= q <= HMAX]:
        d, ch, O, st = solve(h)
        dq, chq, _, stq = solve(h, squares=True)
        r = run(h)
        out[h] = {"d": d, "changes": [(k, h * h % k, v) for k, v in ch] if ch else None, "O": O,
                  "dsq": dq, "changes_sq": [(k, h * h % k, v) for k, v in chq] if chq else None,
                  "status": [int(st), int(stq)]}
        print(f"h = {h} run {r}: |O| = {len(O)}; d = {d} {[(k, h * h % k, v) for k, v in ch] if ch else ''}; "
              f"d_sq = {dq}; status {st},{stq}; t = {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(f"C:/dev/clean/work/R1/s15_d_{HMAX}.json", "w"))

if which == "t2":
    d1 = json.load(open(f"C:/dev/clean/work/R1/s15_d_{HMAX}.json"))
    rows_out = []
    eq = 0
    tot = 0
    diff = []
    kinds = {"small (<= 23)": 0, "middle": 0, "band (> h/2)": 0}
    per_row_max = 0
    lines = []
    for hs, rec in d1.items():
        h = int(hs)
        if rec["d"] is None:
            continue
        rho, ch, O, st = solve(h, only_openings=True)
        tot += 1
        eq += rho == rec["d"]
        if rho != rec["d"]:
            diff.append((h, rho, rec["d"]))
        r, J, F, rows, act, A, Ol = setup(h)
        Fd = dict(F)
        # openings covered by each chosen row of the d-optimum
        for k, old, v in rec["changes"]:
            cov = [j for j in O if k <= Fd[j] and (v + 6 * j) % k in (0, 1, 2)]
            per_row_max = max(per_row_max, len(cov))
            kinds["small (<= 23)" if k <= 23 else ("band (> h/2)" if k > h / 2 else "middle")] += 1
        # per row: maximal windows over the openings, and what each would reopen
        L = {k: [j for (j, rj), Aj in zip(F, A) if Aj == [k]] for k in rows}
        for k in rows:
            best = {}
            for v in range(k):
                if v == act[k]:
                    continue
                cov = tuple(j for j in O if k <= Fd[j] and (v + 6 * j) % k in (0, 1, 2))
                if not cov:
                    continue
                reop = [j for j in L[k] if (v + 6 * j) % k not in (0, 1, 2)]
                if cov not in best or len(reop) < len(best[cov][1]):
                    best[cov] = (v, reop)
            for cov, (v, reop) in best.items():
                if len(cov) >= 2:
                    lines.append(f"h={h} row {k} phase {act[k]}->{v}: closes {list(cov)} reopens {reop}")
    open(f"C:/dev/clean/work/R1/s15_windows_{HMAX}.txt", "w").write("\n".join(lines) + "\n")
    print(f"rho = d at {eq} of {tot} h; differences (h, rho, d): {diff}")
    print(f"changed rows of the d-optima by kind: {kinds}; most openings closed by one changed row: {per_row_max}")

if which == "t3":
    d1 = json.load(open(f"C:/dev/clean/work/R1/s15_d_{HMAX}.json"))
    eq = tot = 0
    diff = []
    nolb = {"small": 0, "middle": 0, "band": 0}
    rowsall = {"small": 0, "middle": 0, "band": 0}
    small_lb_all = 0
    nh41 = 0
    for hs, rec in d1.items():
        h = int(hs)
        r, J, F, rows, act, A, O = setup(h)
        Fd = dict(F)
        L = {k: [j for (j, rj), Aj in zip(F, A) if Aj == [k]] for k in rows}
        for k in rows:
            kind = "small" if k <= 23 else ("band" if k > h / 2 else "middle")
            rowsall[kind] += 1
            nolb[kind] += not L[k]
        if h >= 41:
            nh41 += 1
            small_lb_all += all(L[k] for k in rows if k <= 23)
        # reopen-free cover of O
        var = []
        for k in rows:
            for v in range(k):
                if v == act[k]:
                    continue
                if any((v + 6 * j) % k not in (0, 1, 2) for j in L[k]):
                    continue
                cov = [b for b, j in enumerate(O) if k <= Fd[j] and (v + 6 * j) % k in (0, 1, 2)]
                if cov:
                    var.append((k, v, cov))
        n = len(var)
        M = lil_matrix((len(O) + len(rows), n))
        lb = np.full(len(O) + len(rows), -np.inf)
        ub = np.full(len(O) + len(rows), np.inf)
        ri = {k: len(O) + i for i, k in enumerate(rows)}
        for i, (k, v, cov) in enumerate(var):
            for b in cov:
                M[b, i] = 1
            M[ri[k], i] = 1
        lb[:len(O)] = 1
        ub[len(O):] = 1
        if n == 0:
            rf = None
        else:
            res = milp(c=np.ones(n), constraints=LinearConstraint(M.tocsr(), lb, ub),
                       integrality=np.ones(n), bounds=Bounds(0, 1))
            rf = None if res.x is None else int(round(res.x.sum()))
        tot += 1
        eq += rf == rec["d"]
        if rf != rec["d"]:
            diff.append((h, rec["d"], rf))
    print(f"d = rho_free at {eq} of {tot} h; differences (h, d, rho_free): {diff}")
    print(f"rows with no load-bearing offset, by kind (of all rows over all h): "
          + ", ".join(f"{k}: {nolb[k]} of {rowsall[k]}" for k in nolb))
    print(f"h >= 41 where every row 11..23 has a load-bearing offset: {small_lb_all} of {nh41}")
