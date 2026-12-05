"""Session 70, Part 3 and gate (d): the one-class move graph on the tuples with e >= c* - 2 (the cover of session
69, `session69b.covers`), on 5..19, 5..23, 5..29.
Vertices: the tuples with e >= c* - 2 of a class.  Directed edges: the one-class moves (a row pinned in one class
only, or with no pin, over the fixed columns below e; u - h for class A pins, u + h for class B pins).  N1 keeps
every edge inside the vertex set (checked).
Reported: weak components (sizes, largest e, kinds), and M1: from every non-rigid tuple at c* - 2, a directed path
of one-class moves to a tuple at c*.  Gate (d): the peaks at c* - 2 (any row, any phase on e, by the definition)
against s70_peaks_{q}.json."""
import json
import os
import sys
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from session69b import analyse, covers, fixed  # noqa: E402


def strikes(p, h, u, x):
    return (x - u) % p in (0, h)


def is_peak(F, H, a, t, e):
    m = len(F)
    E = [x for x in range(1, e) if fixed(a, x)]
    for j in range(m):
        for v in range(F[j]):
            if not strikes(F[j], H[j], v, e):
                continue
            if all(strikes(F[j], H[j], v, x) or any(strikes(F[i], H[i], t[i], x) for i in range(m) if i != j)
                   for x in E):
                return False
    return True


def run(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    pk = json.load(open(os.path.join(HERE, f"s70_peaks_{q}.json")))
    print("=== 5..%d" % q)
    for C, PC in zip(d["classes"], pk["classes"]):
        a, cs = C["a"], C["cstar"]
        assert PC["a"] == a
        X = [x for x in range(1, cs - 2) if fixed(a, x)]
        T = covers(F, H, X)
        info = {}
        for t in T:
            e, r0, pins = analyse(F, H, a, t)
            info[t] = (e, r0, pins)
        # gate (d)
        for e0 in (cs - 2, cs - 1):
            if not fixed(a, e0):
                continue
            n_def = sum(1 for t, (e, _, _) in info.items() if e == e0 and is_peak(F, H, a, t, e))
            n_cov = PC["per_e"].get(str(e0), 0)
            print("class", a, "gate (d) e =", e0, "peaks by definition", n_def, "by the cover search", n_cov)
            assert n_def == n_cov
        # the graph
        adj = {t: [] for t in T}
        for t, (e, r0, pins) in info.items():
            if r0 is not None:
                continue
            for j in range(m):
                cl = {c for _, c in pins[j]}
                if len(cl) == 2:
                    continue
                for lab in ("A", "B"):
                    if lab == "A" and "B" in cl or lab == "B" and "A" in cl:
                        continue
                    u2 = (t[j] - H[j]) % F[j] if lab == "A" else (t[j] + H[j]) % F[j]
                    t2 = t[:j] + (u2,) + t[j + 1:]
                    assert t2 in adj, "N1: the neighbour has e >= c* - 2"
                    adj[t].append((t2, F[j], lab, "pins" if pins[j] else "nopins"))
        # weak components
        und = {t: set() for t in T}
        for t, L in adj.items():
            for t2, *_ in L:
                und[t].add(t2)
                und[t2].add(t)
        comp = {}
        comps = []
        for t in T:
            if t in comp:
                continue
            cid = len(comps)
            dq = deque([t])
            comp[t] = cid
            mem = []
            while dq:
                s = dq.popleft()
                mem.append(s)
                for s2 in und[s]:
                    if s2 not in comp:
                        comp[s2] = cid
                        dq.append(s2)
            comps.append(mem)
        desc = Counter()
        for mem in comps:
            es = Counter(info[s][0] for s in mem)
            rig = sum(1 for s in mem if info[s][1] is not None)
            desc[(len(mem), tuple(sorted(es.items())), rig)] += 1
        print("class", a, "c*", cs, "tuples", len(T), "edges", sum(len(L) for L in adj.values()),
              "components", len(comps), "largest", max(len(c) for c in comps))
        for k in sorted(desc, key=lambda k: -k[0])[:8]:
            print("   size", k[0], "e:", dict(k[1]), "rigid", k[2], "x", desc[k])
        # M1: directed reachability to e = c*
        reach = {}

        def reaches(t):
            if info[t][0] == cs:
                return True
            seen = {t}
            dq = deque([t])
            while dq:
                s = dq.popleft()
                for s2, *_ in adj[s]:
                    if info[s2][0] == cs:
                        return True
                    if s2 not in seen:
                        seen.add(s2)
                        dq.append(s2)
            return False

        low = [t for t, (e, r0, _) in info.items() if e == cs - 2 and r0 is None]
        bad = [t for t in low if not reaches(t)]
        peaks_bad = sum(1 for t in bad if is_peak(F, H, a, t, cs - 2))
        undir_bad = [t for t in low if not any(info[s][0] == cs for s in comps[comp[t]])]
        print("   M1: non-rigid at c*-2", len(low), "with no directed path to c*", len(bad), "(of them peaks",
              peaks_bad, ") with no undirected path", len(undir_bad))
        ex = [t for t in low if reaches(t)][:1]
        for t in ex:
            print("   a path example from", t, "moves", adj[t][:3])
        for t in bad[:2]:
            e, r0, pins = info[t]
            print("   exception", t, "e", e, "moves", [(x[1], x[2], x[3], info[x[0]][0]) for x in adj[t]],
                  "pins", {F[j]: pins[j] for j in range(m)})


if __name__ == "__main__":
    for q in [int(v) for v in sys.argv[1:]]:
        run(q)
