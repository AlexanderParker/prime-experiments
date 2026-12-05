"""Session 70, the correction: on 5..23 and 5..29, the classes where c* - 1 is fixed; the tuples alive at c* - 1
(striking every fixed column below it) from the session 65 counts and the tuples at c*; the rows striking c* - 1."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def fixed(a, n):
    return (n + a) % 5 not in (1, 4)


def cls(p, h, u, x):
    r = (x - u) % p
    return "A" if r == 0 else ("B" if r == h else None)


for q in (19, 23, 29):
    d = json.load(open(os.path.join(HERE, f"s65_death_{q}_01234.json")))
    F = d["free"]
    H = [d["h"][str(p)] for p in F]
    for C in d["classes"]:
        a, cs = C["a"], C["cstar"]
        c1 = cs - 1
        if not fixed(a, c1):
            print(q, "class", a, "c*", cs, "c*-1 =", c1, "not fixed")
            continue
        al = next(r["alive"] for r in C["cols"] if r["c"] == c1)
        n = len(C["tuples"])
        print(q, "class", a, "c*", cs, "c*-1 =", c1, "fixed; alive at c*-1:", al, "alive at c*:", n,
              "ending at c*-1:", al - n)
        for T in C["tuples"]:
            t = T["phases"]
            who = [(F[j], cls(F[j], H[j], t[j], c1)) for j in range(len(F)) if cls(F[j], H[j], t[j], c1)]
            pins = {r["p"]: r["pins"] for r in T["rows"]}
            print("   tuple", t, "rows striking c*-1:", who, "pins", pins)
