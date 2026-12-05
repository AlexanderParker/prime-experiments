"""Session 66, line S: the pins of the tuples alive at the death column (run from work/S).

Input: s65_death_{q}_01234.json (session 65: per class of the row 5, the death column c*, the window E = the fixed
columns before c*, the alive tuples at c*).  Two teeth: the free row p at the phase u strikes n iff n = u or
n = u + h_p mod p (h_p = 3^-1 mod p); class A of the row is u mod p, class B is u + h_p mod p.
A pin of the row p in the tuple t over a window W: a column of W struck by p and by no other free row of t.

  R1  the rigid point: the first column of E from which every row has pins in both classes (pins persist as the
      window grows, so a row is two-class pinned from its own point on and the tuple from the largest of them)
  R2  the pin pairs: x_p, y_p = the first pins in the two classes, in window order; d = y_p - x_p, d mod p,
      d // p; the order of the rows by first pin
  R3  the placement: rows in the order of their first pins; g_k = the first column of E struck by none of the
      rows placed before; does the k-th row strike g_k (and is g_k its first pin)
  NR  5..19: the rows pinned in one class, the residue j of c* (c* = u + j h_p mod p), the columns of E in the
      unpinned class and the rows that also strike them; the one-row move components of the alive set
  RUN a rigid tuple's run end: the first fixed column after E congruent to no pin of any row modulo that row
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def strikes(p, h, u, x):
    return (x - u) % p in (0, h)


def cls(p, h, u, x):
    r = (x - u) % p
    return "A" if r == 0 else ("B" if r == h else None)


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def spearman(xs, ys):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = rk(xs), rk(ys)
    n = len(xs)
    if n < 2:
        return None
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1))


def analyse(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = {int(k): v for k, v in d["h"].items()}
    m = len(F)
    out = {"q": q, "free": F, "h": H, "classes": []}
    for C in d["classes"]:
        a, cs, E = C["a"], C["cstar"], C["E"]
        Es = set(E)
        assert E == [n for n in range(1, cs) if fixed(a, n)], "E is not the fixed columns before c*"
        crec = {"a": a, "cstar": cs, "nE": len(E), "tuples": []}
        T = [t["phases"] for t in C["tuples"]]
        for t in T:
            # gate: alive (every column of E struck) and c* open
            assert all(any(strikes(F[j], H[F[j]], t[j], x) for j in range(m)) for x in E)
            assert not any(strikes(F[j], H[F[j]], t[j], cs) for j in range(m))
            st = [[x for x in E if strikes(F[j], H[F[j]], t[j], x)] for j in range(m)]
            cnt = {x: sum(1 for j in range(m) if x in st[j]) for x in E}
            pins = [[x for x in st[j] if cnt[x] == 1] for j in range(m)]
            rows = []
            for j, p in enumerate(F):
                h, u = H[p], t[j]
                pA = [x for x in pins[j] if cls(p, h, u, x) == "A"]
                pB = [x for x in pins[j] if cls(p, h, u, x) == "B"]
                rig = bool(pA and pB)
                r = {"p": p, "u": u, "strikes_E": st[j], "pins": pins[j], "pinsA": pA, "pinsB": pB,
                     "rigid": rig, "first_pin": min(pins[j]) if pins[j] else None}
                if rig:
                    fa, fb = pA[0], pB[0]
                    x, y = min(fa, fb), max(fa, fb)
                    dd = y - x
                    r.update({"pair": [x, y], "pair_classes": [cls(p, h, u, x), cls(p, h, u, y)],
                              "dist": dd, "dist_mod_p": dd % p, "dist_kind": "h" if dd % p == h else
                              ("p-h" if dd % p == p - h else "other"), "dist_units": dd // p,
                              "row_point": y})
                else:
                    # one class pinned (or none): the neighbour keeping the pinned class and the class it adds
                    j3 = (3 * (cs - u)) % p  # c* = u + j h mod p, since h = 3^-1
                    if pA and not pB:
                        kept, add_j, other = "A", p - 1, "B"
                    elif pB and not pA:
                        kept, add_j, other = "B", 2, "A"
                    else:
                        kept, add_j, other = None, None, None
                    oth = []
                    if other:
                        for x in st[j]:
                            if cls(p, h, u, x) == other:
                                oth.append({"x": x, "also": [F[i] for i in range(m) if i != j and x in st[i]]})
                    win_other = [n for n in range(1, cs) if other and cls(p, h, u, n) == other]
                    r.update({"kept": kept, "cstar_j": j3, "added_j": add_j, "other_in_E": oth,
                              "other_in_window": win_other,
                              "other_off_E": [n for n in win_other if n not in Es]})
                rows.append(r)
            trig = all(r["rigid"] for r in rows)
            # R1: the rigid point (column of E from which every row has pins in both classes)
            rp = None
            if trig:
                rp = max(r["row_point"] for r in rows)
                # direct check on the prefixes: rigid at the prefix ending at rp, not at the one before
                def rigid_at(W):
                    Ws = set(W)
                    cn = {x: sum(1 for j in range(m) if strikes(F[j], H[F[j]], t[j], x)) for x in W}
                    for j, p in enumerate(F):
                        h, u = H[p], t[j]
                        ps = [x for x in W if strikes(p, h, u, x) and cn[x] == 1]
                        if not ({cls(p, h, u, x) for x in ps} >= {"A", "B"}):
                            return False
                    return True
                k = E.index(rp)
                assert rigid_at(E[:k + 1]) and not rigid_at(E[:k])
            # R2 order of the first pins
            order = sorted(range(m), key=lambda j: (rows[j]["first_pin"] if rows[j]["first_pin"] else 10 ** 9))
            rho = spearman([F[j] for j in range(m)], [rows[j]["first_pin"] or 10 ** 9 for j in range(m)])
            # R3 placement in the order of first pins
            placed = set()
            steps = []
            for j in order:
                g = next((x for x in E if not any(x in st[i] for i in placed)), None)
                unpl = [F[i] for i in range(m) if i not in placed and g is not None and g in st[i]]
                steps.append({"row": F[j], "g": g, "strikes_g": g is not None and g in st[j],
                              "g_first_pin": g is not None and g == rows[j]["first_pin"],
                              "g_class": cls(F[j], H[F[j]], t[j], g) if g is not None else None,
                              "unplaced_on_g": unpl})
                placed.add(j)
            # RUN: the run end from the pins alone (rigid tuples)
            run_end = None
            if trig:
                n = E[-1] + 1
                while True:
                    if fixed(a, n) and all((n - r["pair"][0]) % r["p"] != 0 and (n - r["pair"][1]) % r["p"] != 0
                                           for r in rows):
                        break
                    n += 1
                run_end = n
            crec["tuples"].append({"phases": t, "rigid": trig, "rigid_point": rp,
                                   "row_points": {r["p"]: r.get("row_point") for r in rows},
                                   "order": [F[j] for j in order], "spearman_p_firstpin": rho,
                                   "npins": sum(len(r["pins"]) for r in rows),
                                   "rows": rows, "placement": steps, "run_end_from_pins": run_end})
        # NR: one-row move components of the alive set
        Ts = [tuple(t) for t in T]
        S = set(Ts)
        idx = {t: i for i, t in enumerate(Ts)}
        par = list(range(len(Ts)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for t in Ts:
            for j, p in enumerate(F):
                for v in range(p):
                    if v != t[j]:
                        t2 = t[:j] + (v,) + t[j + 1:]
                        if t2 in S:
                            par[find(idx[t])] = find(idx[t2])
        comps = {}
        for t in Ts:
            comps.setdefault(find(idx[t]), []).append(t)
        crec["components"] = []
        for cl in comps.values():
            vals = [sorted({t[j] for t in cl}) for j in range(m)]
            prod = 1
            for v in vals:
                prod *= len(v)
            crec["components"].append({"size": len(cl), "phases_per_row": [len(v) for v in vals],
                                       "is_product": prod == len(cl), "rows_free": [F[j] for j in range(m)
                                                                                     if len(vals[j]) > 1]})
        out["classes"].append(crec)
    json.dump(out, open(os.path.join(HERE, f"s66_pins_{q}.json"), "w"))
    return out


def report(o):
    q = o["q"]
    print("=== 5..%d" % q)
    allt = [(c, t) for c in o["classes"] for t in c["tuples"]]
    rig = [(c, t) for c, t in allt if t["rigid"]]
    print("tuples", len(allt), "rigid", len(rig))
    for c in o["classes"]:
        print(" class", c["a"], "c*", c["cstar"], "|E|", c["nE"], "alive", len(c["tuples"]),
              "components", [(k["size"], k["phases_per_row"], k["is_product"]) for k in c["components"]])
    # R1
    rps = [t["rigid_point"] for c, t in rig]
    if rps:
        print("R1 rigid points", sorted(rps), "<= q:", sum(1 for r in rps if r <= q), "of", len(rps))
        for c, t in rig:
            print("   a", c["a"], "c*", c["cstar"], t["phases"], "rp", t["rigid_point"], "row points",
                  t["row_points"], "pins", t["npins"], "order", t["order"], "rho", t["spearman_p_firstpin"])
    # R2
    kinds = {}
    units = {}
    for c, t in rig:
        for r in t["rows"]:
            kinds[r["dist_kind"]] = kinds.get(r["dist_kind"], 0) + 1
            units[r["dist_units"]] = units.get(r["dist_units"], 0) + 1
    print("R2 kinds", kinds, "units", dict(sorted(units.items())))
    for c, t in rig:
        print("   a", c["a"], [(r["p"], r["pair"], r["pair_classes"], r["dist"], r["dist_kind"], r["dist_units"])
                                for r in t["rows"]])
    # R3
    nst = sum(len(t["placement"]) for c, t in allt)
    bad = [(c, t, s) for c, t in allt for s in t["placement"] if not s["strikes_g"]]
    badr = [(c, t, s) for c, t in rig for s in t["placement"] if not s["strikes_g"]]
    fp = sum(1 for c, t in allt for s in t["placement"] if s["g_first_pin"])
    tb = sum(1 for c, t in allt if any(not s["strikes_g"] for s in t["placement"]))
    print("R3 steps", nst, "row misses g", len(bad), "(rigid tuples", len(badr), ") g = first pin", fp,
          "tuples with an exception", tb, "of", len(allt))
    amb = sum(1 for c, t in allt for s in t["placement"] if len(s["unplaced_on_g"]) > 1)
    print("   steps with 2+ unplaced rows on g", amb)
    for c, t, s in bad[:3]:
        print("   instance a", c["a"], "c*", c["cstar"], t["phases"], "order", t["order"], "step", s)
    for c, t in rig[:2]:
        print("   placement a", c["a"], [(s["row"], s["g"], s["strikes_g"], s["g_class"], s["unplaced_on_g"])
                                         for s in t["placement"]])
    # RUN
    if rig:
        ok = sum(1 for c, t in rig if t["run_end_from_pins"] == c["cstar"])
        print("RUN end from pins = c*:", ok, "of", len(rig))
    # NR
    nr = [(c, t, r) for c, t in allt for r in t["rows"] if not r["rigid"]]
    if nr:
        kept = {}
        jj = {}
        why = {"other class has columns of E, all shared": 0, "other class has no column of E": 0}
        offE = 0
        for c, t, r in nr:
            kept[r["kept"]] = kept.get(r["kept"], 0) + 1
            key = (r["kept"], r["cstar_j"] == r["added_j"])
            jj[key] = jj.get(key, 0) + 1
            if r["other_in_E"]:
                assert all(e["also"] for e in r["other_in_E"])
                why["other class has columns of E, all shared"] += 1
            else:
                why["other class has no column of E"] += 1
            if r["other_off_E"]:
                offE += 1
        print("NR rows pinned in one class", len(nr), "kept", kept, "(kept, c* in added class)", jj)
        print("   why", why, "rows with an unpinned-class column on a row-5 column", offE)
        byp = {}
        for c, t, r in nr:
            byp[r["p"]] = byp.get(r["p"], 0) + 1
        print("   by row", dict(sorted(byp.items())))
        sh = {}
        for c, t, r in nr:
            for e in r["other_in_E"]:
                k = len(e["also"])
                sh[k] = sh.get(k, 0) + 1
        print("   other-class columns of E by the number of other rows on them", sh)
        jd = {}
        for c, t, r in nr:
            jd[(r["kept"], r["cstar_j"])] = jd.get((r["kept"], r["cstar_j"]), 0) + 1
        print("   c* residue j (c* = u + j h) by kept class", dict(sorted(jd.items(), key=str)))


if __name__ == "__main__":
    for q in [int(x) for x in sys.argv[1:]]:
        report(analyse(q))
