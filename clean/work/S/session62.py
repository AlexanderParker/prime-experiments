"""Session 62, line S: T3h on the five classes of the row 5 (run from work/S).

Uses the chains of session 60 (s60_class_<q>_5_<a>.json) through session61.chain.
Part T3H: max-flow test of each class, the greedy allocation, the rows behind each link.
"""
import json
import math
import os
import sys

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session61 as s61  # noqa: E402

QS = (19, 23, 29)
EPS = 1e-12


def link_rows(cj, ci, free):
    out = []
    for p in free:
        h = pow(3, -1, p)
        r = (cj - ci) % p
        if r == 0:
            out.append((p, "class"))
        elif r in (h, p - h):
            out.append((p, "phase"))
    return out


def flow(drops, gains, links):
    """drops: {i: need}, gains: {j: g}, links: {(j, i): rows}. Returns value, flow dict."""
    G = nx.DiGraph()
    for j, g in gains.items():
        G.add_edge("s", ("g", j), capacity=g)
    for i, n in drops.items():
        G.add_edge(("d", i), "t", capacity=n)
    for (j, i) in links:
        G.add_edge(("g", j), ("d", i), capacity=math.inf)
    if not drops:
        return 0.0, {}
    val, fd = nx.maximum_flow(G, "s", "t")
    return val, fd


def part_t3h():
    print("== T3H: each gain paid once to the drops linked to it by a class or a phase ==")
    allres = {}
    for q in QS:
        cls = s61.load(q, 5)
        free = cls[0]["free"]
        tot_drops = 0
        exc = []
        greedy_exc = []
        row7_only = 0
        not7 = []
        used_share = []
        link_use = {}
        for a, cl in enumerate(cls):
            ch = s61.chain(cl)
            ch = [r for r in ch if r["c"] <= s61.W2(q)]
            drops = {r["i"]: -r["inc"] for r in ch if r["inc"] < 0}
            gains = {r["i"]: (r["inc"] if math.isfinite(r["inc"]) else 1e9) for r in ch if r["inc"] > 0}
            col = {r["i"]: r["c"] for r in ch}
            links = {}
            for i in drops:
                for j in gains:
                    if j < i:
                        rows = link_rows(col[j], col[i], free)
                        if rows:
                            links[(j, i)] = rows
            tot_drops += len(drops)
            val, fd = flow(drops, gains, links)
            need = sum(drops.values())
            fin_g = sum(g for g in gains.values() if g < 1e8)
            if need > 0:
                used_share.append(val / fin_g if fin_g > 0 else math.nan)
            if val < need - 1e-9:
                # first prefix L that fails
                first = None
                for L in range(1, s61.W2(q) + 1):
                    dL = {i: n for i, n in drops.items() if col[i] <= L}
                    gL = {j: g for j, g in gains.items() if col[j] <= L}
                    lL = {k: v for k, v in links.items() if col[k[1]] <= L}
                    v2, _ = flow(dL, gL, lL)
                    if v2 < sum(dL.values()) - 1e-9:
                        first = L
                        break
                exc.append(dict(q=q, a=a, short=need - val, first_L=first))
            # row 7 only flow
            l7 = {k: v for k, v in links.items() if any(p == 7 for p, _ in v)}
            for i, n in drops.items():
                # can the row 7 links alone pay i in some flow of the whole class? test i alone and all
                v7, _ = flow({i: n}, gains, {k: v for k, v in l7.items() if k[1] == i})
                if v7 >= n - 1e-9:
                    row7_only += 1
                else:
                    srcs = [(j, col[j], round(gains[j], 4), links[(j, i)]) for j in gains if (j, i) in links]
                    not7.append(dict(a=a, i=i, c=col[i], drop=round(-n, 4), sources=srcs))
            # rows behind the links used by the flow
            for (j, i), rows in links.items():
                f = fd.get(("g", j), {}).get(("d", i), 0.0)
                if f > EPS:
                    key = "+".join(f"{p}{'c' if k == 'class' else 'h'}" for p, k in rows)
                    link_use[key] = link_use.get(key, 0.0) + f
            # greedy
            budget = {}
            for r in ch:
                i = r["i"]
                if r["inc"] < 0:
                    rem = -r["inc"]
                    for j in sorted(budget):
                        if (j, i) in links and budget[j] > 0:
                            t = min(budget[j], rem)
                            budget[j] -= t
                            rem -= t
                            if rem <= EPS:
                                break
                    if rem > 1e-9:
                        greedy_exc.append(dict(q=q, a=a, i=i, c=col[i], short=rem))
                elif r["inc"] > 0:
                    budget[i] = r["inc"] if math.isfinite(r["inc"]) else 1e9
            allres[f"{q}_{a}"] = dict(drops={col[i]: n for i, n in drops.items()},
                                      gains={col[j]: g for j, g in gains.items()},
                                      flow=val, need=need,
                                      used={f"{col[j]}->{col[i]}": fd.get(("g", j), {}).get(("d", i), 0.0)
                                            for (j, i) in links
                                            if fd.get(("g", j), {}).get(("d", i), 0.0) > EPS})
        print(f"  5..{q}: drops {tot_drops}; T3h exceptions {len(exc)} {exc}; T3h-greedy exceptions "
              f"{len(greedy_exc)} {greedy_exc[:3]}")
        print(f"     drops paid by the row 7 links alone {row7_only} of {tot_drops}; the others: {not7}")
        print(f"     share of the finite gains used by the flow, per class: "
              f"{[round(x, 3) for x in used_share]}")
        print(f"     flow carried per kind of link (row, c = class, h = phase): "
              f"{ {k: round(v, 4) for k, v in sorted(link_use.items(), key=lambda kv: -kv[1])} }")
        sys.stdout.flush()
    json.dump(allres, open(os.path.join(HERE, "s62_t3h.json"), "w"))


if __name__ == "__main__":
    {"T3H": part_t3h}[sys.argv[1].upper()]()
