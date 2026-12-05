"""Session 61, line S: the prefix slack of a class along its fixed columns (run from work/S).

Uses the chains saved in session 60 (s60_class_<q>_<y>_<i>.json) and the runs counts (s60_runs_<q>.json).

Parts:
  GATE              sum over the classes of the alive starts at L against N(L) of the runs, every L <= W
  SLACK             (a) and (b): spending columns, drops, gains of the sharing columns, tests T1, T2, T3, T1h
  SPLIT             (c): the split of s_f(C) at the rows p <= 3L + 1, L < (q - 1)/3, with its gate
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
QS = (19, 23, 29)
YS = (5, 7)


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def primes_small(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return [int(x) for x in np.flatnonzero(s)]


def rows_of(q):
    return [p for p in primes_small(q) if p >= 5]


def W2(q):
    return (q * q - q) // 6


def n_classes(q, y):
    return math.prod(p for p in rows_of(q) if p <= y)


def load(q, y):
    out = []
    for i in range(n_classes(q, y)):
        out.append(json.load(open(os.path.join(HERE, f"s60_class_{q}_{y}_{i}.json"))))
    return out


def chain(cl):
    """Per column with a start left: mu, mu^R, mu^U, mu^SFc, inc."""
    alive = cl["alive"]
    S = cl["S"]
    delta = cl["delta"]
    rows = []
    for i, c in enumerate(cl["fixed"]):
        a = alive[i]
        if a == 0:
            break
        mu = S[i][3] / a
        muR, muU, muC = S[i][0] / a, S[i][1] / a, S[i][2] / a
        inc = math.log(1 - delta) - (math.log(1 - mu) if mu < 1 else -math.inf)
        rows.append(dict(i=i + 1, c=c, mu=mu, muR=muR, muU=muU, muC=muC, inc=inc))
    return rows


def part_gate():
    print("== GATE: sum over the classes of the alive starts = N(L) of the runs ==")
    for q in QS:
        N = json.load(open(os.path.join(HERE, f"s60_runs_{q}.json")))["N"]
        for y in YS:
            cls = load(q, y)
            diffs = 0
            for L in range(1, W2(q) + 1):
                tot = 0
                for cl in cls:
                    k = sum(1 for c in cl["fixed"] if c <= L)
                    tot += cl["alive"][k]
                if round(tot) != N[str(L)]:
                    diffs += 1
            print(f"  5..{q}, y = {y}: {len(cls)} classes, L = 1..{W2(q)}, differences {diffs}; "
                  f"N(q) = {N[str(q)]:,}")
    print(f"  {stamp()}")


def part_slack():
    print("== SLACK: the prefix slack s_f(i) along the fixed columns ==")
    summary = {}
    for q in QS:
        free_all = rows_of(q)
        for y in YS:
            cls = load(q, y)
            free = [p for p in free_all if p > y]
            hs = {p: pow(3, -1, p) for p in free}
            nspend = 0
            maxdrop = 0.0
            maxdrop_at = None
            min_after = math.inf
            min_after_at = None
            min_all = math.inf
            exc = {"T1": [], "T2": [], "T3": [], "T1h": []}
            spend_pos = []
            ratio_T1 = []
            nshare_rows = []
            for ci, cl in enumerate(cls):
                ch = chain(cl)
                s = 0.0
                seen_spend = False
                budget = {}
                for r in ch:
                    i = r["i"]
                    inc = r["inc"]
                    if inc < 0:
                        nspend += 1
                        spend_pos.append(i)
                        if -inc > maxdrop:
                            maxdrop, maxdrop_at = -inc, (ci, cl["f"], i, r["c"])
                        c = r["c"]
                        earlier = ch[:i - 1]
                        Jp = {p: [e["i"] for e in earlier if (e["c"] - c) % p == 0] for p in free}
                        Jh = {p: [e["i"] for e in earlier if (e["c"] - c) % p in (hs[p], p - hs[p])]
                              for p in free}
                        U = sorted(set(j for p in free for j in Jp[p]))
                        Uh = sorted(set(U) | set(j for p in free for j in Jh[p]))
                        gain = {e["i"]: max(e["inc"], 0.0) for e in earlier}
                        g1 = sum(gain[j] for j in U)
                        g2 = max((sum(gain[j] for j in Jp[p]), p) for p in free)
                        g1h = sum(gain[j] for j in Uh)
                        need = -inc
                        nshare_rows.append(sum(1 for p in free if Jp[p]))
                        ratio_T1.append(g1 / need if need > 0 else math.inf)
                        info = dict(cls=ci, f=cl["f"], i=i, c=c, mu=r["mu"], muR=r["muR"], muU=r["muU"],
                                    muC=r["muC"], drop=inc, gainT1=g1, best_row=g2[1], gainT2=g2[0],
                                    gainT1h=g1h, share_cols=U,
                                    rows={p: Jp[p] for p in free if Jp[p]})
                        if g1 < need - 1e-12:
                            exc["T1"].append(info)
                        if g2[0] < need - 1e-12:
                            exc["T2"].append(info)
                        if g1h < need - 1e-12:
                            exc["T1h"].append(info)
                        # T3: draw on the budgets of U, oldest first
                        rem = need
                        for j in U:
                            take = min(budget.get(j, 0.0), rem)
                            budget[j] = budget.get(j, 0.0) - take
                            rem -= take
                            if rem <= 1e-12:
                                break
                        if rem > 1e-12:
                            exc["T3"].append(dict(info, short=rem))
                    else:
                        budget[i] = inc if math.isfinite(inc) else 0.0
                    s += inc
                    if math.isfinite(s):
                        if s < min_all:
                            min_all = s
                        if seen_spend and s < min_after:
                            min_after, min_after_at = s, (ci, cl["f"], i, r["c"])
                    if inc < 0:
                        seen_spend = True
            key = f"{q}_{y}"
            summary[key] = dict(nspend=nspend, maxdrop=maxdrop, maxdrop_at=maxdrop_at, min_after=min_after,
                                min_after_at=min_after_at, min_all=min_all,
                                exc={k: len(v) for k, v in exc.items()},
                                spend_i=(min(spend_pos), max(spend_pos)) if spend_pos else None,
                                least_T1_ratio=min(ratio_T1) if ratio_T1 else None,
                                share_rows=(min(nshare_rows), max(nshare_rows)) if nshare_rows else None)
            json.dump(dict(summary=summary[key], exc=exc), open(os.path.join(HERE, f"s61_slack_{key}.json"), "w"),
                      default=str)
            print(f"  5..{q}, y = {y}: spending columns {nspend} (i from {summary[key]['spend_i']}), "
                  f"largest drop {maxdrop:.4f} at (class, f, i, column) {maxdrop_at}; least s_f after the first "
                  f"spending {min_after:.4f} at {min_after_at}; least s_f {min_all:.4f}")
            print(f"     exceptions T1 {len(exc['T1'])}, T2 {len(exc['T2'])}, T3 {len(exc['T3'])}, "
                  f"T1h {len(exc['T1h'])}; least gain/drop (T1) {summary[key]['least_T1_ratio']:.3f}; "
                  f"rows sharing a class with the spending column {summary[key]['share_rows']}")
            for name in ("T1", "T2", "T3"):
                for e in exc[name][:2]:
                    print(f"     {name} instance: class {e['cls']} f = {e['f']}, i = {e['i']}, column {e['c']}, "
                          f"mu chain R {e['muR']:.4f} U {e['muU']:.4f} SFc {e['muC']:.4f} mu {e['mu']:.4f}, "
                          f"drop {e['drop']:.4f}, gains T1 {e['gainT1']:.4f} (columns {e['share_cols']}), "
                          f"best row {e['best_row']} {e['gainT2']:.4f}, T1h {e['gainT1h']:.4f}"
                          + (f", short {e['short']:.4f}" if 'short' in e else "") + f", rows {e['rows']}")
            sys.stdout.flush()
    print(f"  {stamp()}")


def part_split():
    print("== SPLIT: s_f(C) = small-row part + rest at the rows p <= 3L + 1, L < (q - 1)/3 ==")
    for q in QS:
        free_all = rows_of(q)
        for y in YS:
            cls = load(q, y)
            free = [p for p in free_all if p > y]
            Lmax = max(L for L in range(1, q) if 3 * L + 1 < q)
            gate_err = 0.0
            neg_rest = []
            cells = 0
            share_small = []
            for cl in cls:
                fixed = cl["fixed"]
                for L in range(1, Lmax + 1):
                    small = [p for p in free if p <= 3 * L + 1]
                    big = [p for p in free if p > 3 * L + 1]
                    O = [c for c in fixed if c <= L]
                    C = len(O)
                    alive = cl["alive"][C]
                    if alive == 0 or C == 0:
                        continue
                    cf = alive / cl["ntot"]
                    db = math.prod(1 - 2 / p for p in big)
                    z = 1 - db
                    # law of X_s over the small tuples
                    if small:
                        hs = [pow(3, -1, p) for p in small]
                        tuples = itertools.product(*[range(p) for p in small])
                        ns = math.prod(small)
                        arr = np.array(list(itertools.product(*[range(p) for p in small])), dtype=np.int32) \
                            if ns <= 3_000_000 else None
                        if arr is None:
                            # chunked enumeration
                            Xc = np.zeros(C + 1, dtype=np.int64)
                            strides = [math.prod(small[j + 1:]) for j in range(len(small))]
                            for a0 in range(0, ns, 2_000_000):
                                ids = np.arange(a0, min(ns, a0 + 2_000_000), dtype=np.int64)
                                u = np.stack([(ids // strides[j]) % p for j, p in enumerate(small)], axis=1)
                                X = np.zeros(u.shape[0], dtype=np.int32)
                                for c in O:
                                    hit = np.zeros(u.shape[0], dtype=bool)
                                    for j, p in enumerate(small):
                                        hit |= (u[:, j] == c % p) | ((u[:, j] + hs[j]) % p == c % p)
                                    X += ~hit
                                Xc += np.bincount(X, minlength=C + 1)
                        else:
                            X = np.zeros(arr.shape[0], dtype=np.int32)
                            for c in O:
                                hit = np.zeros(arr.shape[0], dtype=bool)
                                for j, p in enumerate(small):
                                    hit |= (arr[:, j] == c % p) | ((arr[:, j] + hs[j]) % p == c % p)
                                X += ~hit
                            Xc = np.bincount(X, minlength=C + 1)
                        a = Xc / ns
                    else:
                        a = np.zeros(C + 1)
                        a[C] = 1.0
                    cb = [sum(math.comb(k, t) * (-1) ** t * math.prod(1 - 2 * t / p for p in big)
                              for t in range(k + 1)) for k in range(C + 1)]
                    cf2 = float(sum(a[k] * cb[k] for k in range(C + 1)))
                    gate_err = max(gate_err, abs(cf2 - cf) / cf)
                    Ez = float(sum(a[k] * z ** k for k in range(C + 1)))
                    delta = cl["delta"]
                    s_small = C * math.log(1 - delta) - math.log(Ez)
                    s_rest = math.log(Ez) - math.log(cf)
                    cells += 1
                    if s_rest < -1e-12:
                        neg_rest.append((cl["f"], L, s_rest))
                    tot = s_small + s_rest
                    share_small.append((s_small / tot if tot > 1e-12 else math.nan, s_small, s_rest, L, cl["f"]))
            fin = [t for t in share_small if not math.isnan(t[0])]
            print(f"  5..{q}, y = {y}: L = 1..{Lmax}, cells {cells}, gate (exact c_f by the rows above 3L + 1 "
                  f"against the chain) largest relative error {gate_err:.2e}; rest < 0 at {len(neg_rest)} "
                  f"cells {neg_rest[:3]}")
            if fin:
                lo = min(fin)
                print(f"     small-row share of s_f(C): least {lo[0]:.3f} (s_small {lo[1]:.4f}, rest {lo[2]:.4f}, "
                      f"L = {lo[3]}, f = {lo[4]}); cells with the small part the larger: "
                      f"{sum(1 for t in fin if t[1] >= t[2])} of {len(fin)}; least rest "
                      f"{min(t[2] for t in fin):.4f}, largest rest {max(t[2] for t in fin):.4f}")
            sys.stdout.flush()
    print(f"  {stamp()}")


if __name__ == "__main__":
    part = sys.argv[1].upper()
    {"GATE": part_gate, "SLACK": part_slack, "SPLIT": part_split}[part]()
