"""Session 63, line S: a test family with negative prefixes of a row-5 class (run from work/S).

Machine: the rows {5} ∪ F, two teeth, window 1..L; class a of the row 5 (fixed columns: (n + a) mod 5 not in {1, 4});
free row p at the phase u strikes the column n iff n = u or n = u + h_p mod p (h_p = 3^-1 mod p).

Parts:
  SEARCH          every F of primes 7..53 with prod F <= 2e5: the least left-to-right prefix slack of each class
  STUDY F...      one set F: per class, per L: s_a(L), the best order (exact subset search), the fixed rules,
                  forward T3h, T3h-W, and the spare rows (H2)
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
PR = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def fixed_cols(a, Lmax):
    return [n for n in range(1, Lmax + 1) if (n + a) % 5 not in (1, 4)]


def tuples(F):
    nt = math.prod(F)
    ids = np.arange(nt, dtype=np.int64)
    strides = [math.prod(F[j + 1:]) for j in range(len(F))]
    return np.stack([((ids // strides[j]) % p).astype(np.int32) for j, p in enumerate(F)], axis=1)


def struck(u, F, c):
    hit = np.zeros(u.shape[0], dtype=bool)
    for j, p in enumerate(F):
        h = pow(3, -1, p)
        r = c % p
        hit |= (u[:, j] == r) | ((u[:, j] + h) % p == r)
    return hit


def ln1md(F):
    return sum(math.log(1 - 2 / p) for p in F)


def left_chain(F, a, u=None, Lcap=400):
    """alive counts after each fixed column, left to right, until empty."""
    if u is None:
        u = tuples(F)
    nt = u.shape[0]
    delta = math.exp(ln1md(F))
    alive = np.ones(nt, dtype=bool)
    cols, al = [], []
    for c in fixed_cols(a, Lcap):
        alive &= struck(u, F, c)
        cols.append(c)
        al.append(int(alive.sum()))
        if al[-1] == 0:
            break
    s = [ (k + 1) * math.log(1 - delta) - (math.log(al[k] / nt) if al[k] else -math.inf) for k in range(len(al))]
    return cols, al, s, delta


def part_search():
    out = []
    sets = []
    for k in range(1, 7):
        for F in itertools.combinations(PR, k):
            if math.prod(F) <= 200_000:
                sets.append(list(F))
    print(f"== SEARCH: {len(sets)} sets F, prod F <= 2e5 ==")
    for F in sets:
        u = tuples(F)
        worst = (math.inf, None, None)
        for a in range(5):
            cols, al, s, delta = left_chain(F, a, u)
            for k, v in enumerate(s):
                if v < worst[0]:
                    worst = (v, a, cols[k])
        out.append(dict(F=F, prod=math.prod(F), least=worst[0], a=worst[1], L=worst[2]))
    neg = [o for o in out if o["least"] < -1e-12]
    print(f"  sets with a negative prefix: {len(neg)} of {len(out)}")
    for o in sorted(neg, key=lambda o: o["prod"])[:12]:
        print(f"    F = {o['F']} (prod {o['prod']}): least prefix slack {o['least']:.4f} at class {o['a']}, L = {o['L']}")
    print("  deepest:")
    for o in sorted(neg, key=lambda o: o["least"])[:8]:
        print(f"    F = {o['F']} (prod {o['prod']}): least prefix slack {o['least']:.4f} at class {o['a']}, L = {o['L']}")
    # by size
    for k in range(1, 7):
        tot = [o for o in out if len(o["F"]) == k]
        nk = [o for o in neg if len(o["F"]) == k]
        print(f"  |F| = {k}: {len(nk)} of {len(tot)} with a negative prefix")
    pos = [o for o in out if o["least"] >= -1e-12]
    json.dump(out, open(os.path.join(HERE, "s63_search.json"), "w"))
    print(f"  [{time.time() - T0:.0f}s]")


def masks_of(u, F, cols):
    m = np.zeros(u.shape[0], dtype=np.int64)
    for k, c in enumerate(cols):
        m |= struck(u, F, c).astype(np.int64) << k
    return m


def superset_counts(m, C):
    cnt = np.bincount(m, minlength=1 << C).astype(np.float64)
    for b in range(C):
        bit = 1 << b
        idx = np.arange(1 << C)
        sel = (idx & bit) == 0
        cnt[idx[sel]] += cnt[idx[sel] | bit]
    return cnt


def order_slacks(m, nt, order, lnz):
    """prefix slacks along an order of column indices (bits)."""
    out = []
    S = 0
    for k, b in enumerate(order):
        S |= 1 << b
        g = int(((m & S) == S).sum())
        out.append((k + 1) * lnz - (math.log(g / nt) if g else -math.inf))
    return out


def rules(C):
    lr = list(range(C))
    rl = lr[::-1]
    ends = []
    i, j = 0, C - 1
    while i <= j:
        ends.append(i)
        if j != i:
            ends.append(j)
        i += 1
        j -= 1
    mid = (C - 1) // 2
    co = [mid]
    for d in range(1, C):
        for x in (mid + d, mid - d):
            if 0 <= x < C and x not in co:
                co.append(x)
    return {"left-right": lr, "right-left": rl, "both ends": ends, "centre out": co}


def greedy_order(m, nt, C, lnz):
    S = 0
    order = []
    for _ in range(C):
        best = None
        for b in range(C):
            if S >> b & 1:
                continue
            T = S | (1 << b)
            g = int(((m & T) == T).sum())
            sl = (len(order) + 1) * lnz - (math.log(g / nt) if g else -math.inf)
            if best is None or sl > best[0]:
                best = (sl, b)
        order.append(best[1])
        S |= 1 << best[1]
    return order


def exists_order(m, nt, C, lnz):
    g = superset_counts(m, C)
    idx = np.arange(1 << C)
    pc = np.array([bin(x).count("1") for x in range(1 << C)])
    with np.errstate(divide="ignore"):
        s = pc * lnz - np.log(g / nt)
    good = s >= -1e-12
    R = np.zeros(1 << C, dtype=bool)
    R[0] = True
    for _ in range(C):
        new = R.copy()
        for b in range(C):
            bit = 1 << b
            has = (idx & bit) != 0
            new[has] |= R[idx[has] ^ bit]
        R = new & good
        R[0] = True
    return bool(R[(1 << C) - 1])


def links_of(cols, F):
    L = {}
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i == j:
                continue
            rows = []
            for p in F:
                h = pow(3, -1, p)
                r = (cols[j] - cols[i]) % p
                if r == 0 or r in (h, p - h):
                    rows.append(p)
            if rows:
                L[(j, i)] = rows
    return L


def flow_ok(incs, links, forward):
    import networkx as nx
    G = nx.DiGraph()
    need = 0.0
    for k, v in enumerate(incs):
        if v > 0:
            G.add_edge("s", ("g", k), capacity=v if math.isfinite(v) else 1e9)
        elif v < 0:
            G.add_edge(("d", k), "t", capacity=-v)
            need += -v
    if need == 0:
        return True
    for (j, i) in links:
        if incs[j] > 0 and incs[i] < 0 and (j < i or not forward):
            G.add_edge(("g", j), ("d", i), capacity=math.inf)
    if "s" not in G or "t" not in G:
        return False
    val, _ = nx.maximum_flow(G, "s", "t")
    return val >= need - 1e-9


def incs_along(m, nt, order, lnz):
    s = order_slacks(m, nt, order, lnz)
    return [s[0]] + [s[k] - s[k - 1] for k in range(1, len(s))]


def part_study(F):
    F = sorted(F)
    u = tuples(F)
    nt = u.shape[0]
    lnz = ln1md(F)
    lnz = math.log(1 - math.exp(lnz))
    print(f"== STUDY F = {F}: rows 5 and F, prod F = {nt}, delta = {math.exp(ln1md(F)):.4f} ==")
    cells = []
    for a in range(5):
        cols_all, al, s_lr, delta = left_chain(F, a, u)
        for k in range(len(cols_all)):
            if al[k] == 0:
                break
            L = cols_all[k]
            cols = cols_all[:k + 1]
            C = len(cols)
            minpref = min(s_lr[:k + 1])
            if minpref >= -1e-12:
                continue
            m = masks_of(u, F, cols)
            cell = dict(a=a, L=L, C=C, s=s_lr[k], minpref=minpref,
                        first_neg=next(cols_all[t] for t in range(k + 1) if s_lr[t] < -1e-12))
            rl = rules(C)
            cell["rules"] = {name: min(order_slacks(m, nt, o, lnz)) >= -1e-12 for name, o in rl.items()}
            go = greedy_order(m, nt, C, lnz)
            cell["rules"]["greedy"] = min(order_slacks(m, nt, go, lnz)) >= -1e-12
            cell["exists"] = exists_order(m, nt, C, lnz) if C <= 18 else None
            lk = links_of(cols, F)
            inc_lr = incs_along(m, nt, list(range(C)), lnz)
            cell["T3h"] = flow_ok(inc_lr, lk, True)
            cell["T3hW"] = flow_ok(inc_lr, lk, False)
            if cell["rules"]["greedy"]:
                lk_g = {}
                pos = {b: t for t, b in enumerate(go)}
                for (j, i), rows in lk.items():
                    lk_g[(pos[j], pos[i])] = rows
                cell["T3h_greedy_order"] = flow_ok(incs_along(m, nt, go, lnz), lk_g, True)
            else:
                cell["T3h_greedy_order"] = None
            cell["spare"] = [p for p in F if p > L]
            cell["greedy_order"] = [cols[b] for b in go]
            cells.append(cell)
    for c in (cells if VERBOSE else []):
        print(f"  class {c['a']} L = {c['L']} (C = {c['C']}): s = {c['s']:.4f}, first negative prefix at L = "
              f"{c['first_neg']} (least {c['minpref']:.4f}); order exists {c['exists']}; rules {c['rules']}; "
              f"T3h {c['T3h']}, T3h-W {c['T3hW']}, T3h in the greedy order {c['T3h_greedy_order']}; "
              f"rows p > L {c['spare']}")
    json.dump(cells, open(os.path.join(HERE, f"s63_study_{'_'.join(map(str, F))}.json"), "w"))
    print(f"  [{time.time() - T0:.0f}s]")
    return cells


VERBOSE = True

FAMILY = [[7], [7, 11], [7, 13], [7, 53], [7, 11, 13], [7, 11, 19], [7, 13, 17, 19], [7, 11, 13, 17],
          [7, 11, 13, 19], [7, 11, 13, 17, 23], [7, 11, 13, 17, 29]]


def part_agg():
    global VERBOSE
    VERBOSE = False
    print("== AGG: the family ==")
    rows = []
    for F in FAMILY:
        cells = part_study(F)
        neg = [c for c in cells if c["s"] < -1e-12]
        pos = [c for c in cells if c["s"] >= -1e-12]
        r = dict(F=F, cells=len(cells), neg=len(neg), pos=len(pos),
                 exists=sum(1 for c in pos if c["exists"]),
                 exists_unknown=sum(1 for c in pos if c["exists"] is None),
                 rules={k: sum(1 for c in pos if c["rules"][k]) for k in pos[0]["rules"]} if pos else {},
                 T3h=sum(1 for c in pos if c["T3h"]), T3hW=sum(1 for c in pos if c["T3hW"]),
                 T3hG=sum(1 for c in pos if c["T3h_greedy_order"]),
                 negL=sorted(set((c["a"], c["L"]) for c in neg)),
                 spare_neg=all(c["spare"] for c in neg),
                 Lmax_neg=max((c["L"] for c in neg), default=None))
        rows.append(r)
        print(f"  F = {F}: cells with a negative left-to-right prefix {r['cells']}: window negative {r['neg']} "
              f"(class, L) {r['negL']}; window >= 0: {r['pos']}, an order exists {r['exists']} "
              f"(unknown {r['exists_unknown']}), rules {r['rules']}, T3h {r['T3h']}, T3h-W {r['T3hW']}, "
              f"T3h in the greedy order {r['T3hG']}; every negative window has a row p > L: {r['spare_neg']}")
        bad = [c for c in pos if c["exists"] is False or (c["exists"] and not c["rules"]["greedy"])
               or (c["rules"]["greedy"] and not c["T3h_greedy_order"])]
        for c in bad[:4]:
            print(f"     exception: class {c['a']} L = {c['L']} C = {c['C']} s = {c['s']:.4f} exists {c['exists']} "
                  f"rules {c['rules']} T3h-greedy-order {c['T3h_greedy_order']} order {c['greedy_order']}")
        sys.stdout.flush()
    json.dump(rows, open(os.path.join(HERE, "s63_agg.json"), "w"))


if __name__ == "__main__":
    part = sys.argv[1].upper()
    if part == "SEARCH":
        part_search()
    elif part == "STUDY":
        part_study([int(x) for x in sys.argv[2:]])
    elif part == "AGG":
        part_agg()
