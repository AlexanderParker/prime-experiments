"""Session 71, Parts 2 and 3: the descent of the peaks, and the top of the ladder.
All peaks per class from the session 70 cover search (`session70.run_class`).  For each peak at e > f_{m+1}: its
one-row neighbours that are peaks with e' < e (descent neighbours).  D1: one exists.  D2: one ends at the fixed
column just below e.  D3: the peaks per fixed column, and the rung width (peaks that are some descent target).
Mechanism per descent move: the moved row's kind in the upper peak, the class of the lost pin e', the moved row's
kind in the lower peak.  Part 3: at c* and c* - 2, the columns of E struck twice or more, their rows, whether each
is the residue repeat of a pin; Q1: D >= e - f_{m+1}."""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from session70 import run_class, fixed  # noqa: E402


def kinds_of(F, H, a, t, e):
    """pins per row (class A list, class B list) over the fixed columns below e, and the strikes per column"""
    m = len(F)
    E = [x for x in range(1, e) if fixed(a, x)]
    who = {x: [(j, "A" if (x - t[j]) % F[j] == 0 else "B") for j in range(m) if (x - t[j]) % F[j] in (0, H[j])]
           for x in E}
    pins = [([], []) for _ in range(m)]
    for x, w in who.items():
        if len(w) == 1:
            j, c = w[0]
            pins[j][0 if c == "A" else 1].append(x)
    return E, who, pins


def kind(pa, pb):
    return "AB" if pa and pb else ("A" if pa else ("B" if pb else "-"))


def run(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    print("=== 5..%d" % q, flush=True)
    tot = Counter()
    mech = Counter()
    q1 = Counter()
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        X, P, st = run_class(F, H, a, cs, brute=False)
        peak = {p[0]: p[1] for p in P}
        fm1 = X[m]
        fixed_cols = [x for x in X if fm1 <= x <= cs]
        prev = {x: max(y for y in X if y < x) for x in X[1:]}
        d1_bad = []
        d2_bad = 0
        n_up = 0
        target = Counter()
        stepc = Counter()
        for t, e, kinds, npin in P:
            if e <= fm1:
                continue
            n_up += 1
            best = None
            tgts = []
            for j in range(m):
                for v in range(F[j]):
                    if v == t[j]:
                        continue
                    t2 = t[:j] + (v,) + t[j + 1:]
                    e2 = peak.get(t2)
                    if e2 is not None and e2 < e:
                        tgts.append((e2, j, v, t2))
            if not tgts:
                d1_bad.append((t, e))
                continue
            for e2, j, v, t2 in tgts:
                target[t2] += 1
            e2 = max(x[0] for x in tgts)
            stepc[e - e2] += 1
            if e2 != prev[e]:
                d2_bad += 1
            # mechanism, on the least-step descent moves
            for e2b, j, v, t2 in tgts:
                if e2b != e2:
                    continue
                _, _, pins_up = kinds_of(F, H, a, t, e)
                _, _, pins_lo = kinds_of(F, H, a, t2, e2)
                lostc = "A" if e2 in pins_up[j][0] else ("B" if e2 in pins_up[j][1] else "?")
                mech[(kind(*pins_up[j]), lostc, kind(*pins_lo[j]))] += 1
        per_e = Counter(p[1] for p in P)
        rung = Counter(peak[t2] for t2 in target)
        top = sorted(per_e)[-4:]
        print("class", a, "c*", cs, "peaks", len(P), "above f_{m+1}", n_up, "D1 exceptions", len(d1_bad),
              "D2 exceptions", d2_bad, "steps", dict(sorted(stepc.items())), flush=True)
        print("   peaks per fixed column f_{m+1}..c*:", [(x, per_e.get(x, 0)) for x in fixed_cols])
        print("   rung width (descent targets per e):", [(x, rung.get(x, 0)) for x in fixed_cols])
        unreached = [x for x in sorted(per_e) if x < cs and rung.get(x, 0) == 0 and any(y > x for y in per_e)]
        print("   peak ends below c* reached by no descent:", unreached)
        for t, e in d1_bad[:3]:
            _, who, pins = kinds_of(F, H, a, t, e)
            print("   D1 exception", t, "e", e, "pins", {F[j]: pins[j] for j in range(m)})
        tot["peaks"] += len(P)
        tot["up"] += n_up
        tot["d1"] += len(d1_bad)
        tot["d2"] += d2_bad
        # Part 3
        for e0 in (cs, cs - 2):
            for t, e, kinds, npin in P:
                if e != e0:
                    continue
                E, who, pins = kinds_of(F, H, a, t, e)
                multi = {x: w for x, w in who.items() if len(w) >= 2}
                npins = sum(len(pa) + len(pb) for pa, pb in pins)
                rep = 0
                for x, w in multi.items():
                    if any((pins[j][0] if c == "A" else pins[j][1]) for j, c in w):
                        rep += 1
                D = len(multi)
                q1[("e=c*" if e0 == cs else "e=c*-2", "Q1 holds" if D >= e - fm1 else "Q1 fails")] += 1
                q1[("e=c*" if e0 == cs else "e=c*-2", "all multi are residue repeats", rep == D)] += 1
                tot["q1_" + str(e0 == cs)] += 1
                if tot["shown_" + str(e0 == cs)] < 2:
                    tot["shown_" + str(e0 == cs)] += 1
                    print("   top", "c*" if e0 == cs else "c*-2", t, "e", e, "|E|", len(E), "pins", npins, "D", D,
                          "e-f_{m+1}", e - fm1, "residue repeats", rep,
                          "multi:", {x: [(F[j], c) for j, c in w] for x, w in multi.items()})
    # Q1 on every peak
    print("totals", dict(tot))
    print("mechanism (upper kind, lost pin class, lower kind):", dict(mech.most_common()))
    print("Part 3:", dict(q1))


def q1_all(q):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    m = len(F)
    c = Counter()
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        X, P, st = run_class(F, H, a, cs, brute=False)
        fm1 = X[m]
        for t, e, kinds, npin in P:
            npins = sum(bin(pa).count("1") + bin(pb).count("1") for pa, pb in npin)
            nE = sum(1 for x in X if x < e)
            D = nE - npins
            c[("Q1 holds" if D >= e - fm1 else "Q1 fails", e - fm1 if e - fm1 <= 1 else ">=2")] += 1
    print("=== 5..%d Q1 over every peak:" % q, dict(c))


if __name__ == "__main__":
    for q in [int(v) for v in sys.argv[1:]]:
        run(q)
        q1_all(q)
