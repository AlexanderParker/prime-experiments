"""Session 147: the landings read by the window certificate; WS, NC and WL.

Uses the walk functions of session146a.py (imported unchanged): R_k(n) and D_k(n) on |x| classes, shortest walks.
For each landing y (a nearest twin column of level >= k reached only by detour), v = v_3(y):
- S+(q), S-(q): the classes r mod q with T^v(6r) = +1 or -1 mod q, for each member q of y; whether n mod q is in them.
- every column x of the walk with level >= v: is 6x = T^v(6n') for an integer n' (integer inversion of T)? If so,
  do its legs T^v(6n') -+ 1 carry a member of y?
- window: both members below F_v^2, F_v = 2 * 3^(v+1) - 1.
WS: every column of level >= k with both members below F_k^2 has no step to level >= k.
WL: some nearest landing lies in its own window.
Every factorization complete (sympy factorint, no cap).
Usage: session147a.py gate -> session147a_out.txt ; session147a.py wide -> session147a_wide.txt
"""
import sys

from sympy import integer_nthroot

import session146a as S

DIR = "C:/dev/clean/work/S/"
GATE = [(34, 1), (2, 2), (7, 2), (8, 2), (9, 2), (11, 2),
        (368, 1), (520, 1), (746, 1), (840, 1), (851, 1), (1451, 1), (1600, 1), (2224, 1)]


def F(v):
    return 2 * 3 ** (v + 1) - 1


def in_window(y):
    v = S.v3(y)
    return 6 * y + 1 < F(v) ** 2


def tc_mod(x, q):
    return (x * x * x - 3 * x) % q


def base_classes(q, v):
    plus, minus = [], []
    for r in range(q):
        x = 6 * r % q
        for _ in range(v):
            x = tc_mod(x, q)
        if x == 1:
            plus.append(r)
        elif x == q - 1:
            minus.append(r)
    return plus, minus


def tc_inverse(Y):
    """Integer y with y^3 - 3y = Y, or None."""
    s = -1 if Y < 0 else 1
    a, _ = integer_nthroot(abs(Y), 3)
    for y0 in range(a - 2, a + 3):
        for y in (s * y0,):
            if y * y * y - 3 * y == Y:
                return y
    return None


def tower_base(x, v):
    """n' with 6x = T^v(6n'), or None."""
    Y = 6 * x
    for _ in range(v):
        Y = tc_inverse(Y)
        if Y is None:
            return None
    return Y // 6 if Y % 6 == 0 else None


def ws_check(dist, k):
    cols = exc = 0
    for z in dist:
        if S.v3(z) >= k and 6 * z + 1 < F(k) ** 2:
            cols += 1
            if S.edges(z, k, True):
                exc += 1
    return cols, exc


def nearest(n, k):
    c0 = S.leg_column(n, k)
    distR, predR = S.bfs(c0, k, False)
    distD, _ = S.bfs(c0, k, True)
    deepR = [c for c in distR if c != c0 and S.is_twin(c) and S.v3(c) >= k]
    deepD = [c for c in distD if c != c0 and S.is_twin(c) and S.v3(c) >= k]
    return c0, distR, predR, deepR, deepD


def gate():
    out = []

    def pr(s):
        out.append(s)
        open(DIR + "session147a_out.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

    pr("# Session 147: the landings read by the window certificate (session147a.py gate)")
    pr("")
    pr("S+(q), S-(q): the classes r mod q with T^v(6r) = +1, -1 mod q (sizes, least five). Every factorization "
       "complete (sympy factorint, no cap).")
    pr("")
    rows = []
    for n, k in GATE:
        S._fac.clear()
        S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, k)
        wsc, wse = ws_check(distR, k)
        dmin = min(distR[c] for c in deepR)
        targets = sorted(c for c in deepR if distR[c] == dmin)
        pr(f"### (n, k) = ({n}, {k}); leg column {c0}; nearest twin columns of level >= {k}: {targets} at distance "
           f"{dmin}; WS: {wsc} columns of level >= {k} in the level-{k} window, exceptions {wse}")
        wl = any(in_window(t) for t in targets)
        own_any = False
        tp_any = False
        for t in targets:
            v = S.v3(t)
            pr(f"- landing {t}: level {v}, members ({6 * t - 1}, {6 * t + 1}), F_{v}^2 = {F(v) ** 2}, own window: "
               f"{'yes' if in_window(t) else 'no'}")
            for q in (6 * t - 1, 6 * t + 1):
                plus, minus = base_classes(q, v)
                nm = n % q
                own = nm in plus or nm in minus
                own_any |= own
                pr(f"    member {q}: |S+| = {len(plus)} (least {plus[:5]}), |S-| = {len(minus)} (least {minus[:5]}); "
                   f"own base n = {n} = {nm} mod {q}: {'in S+' if nm in plus else 'in S-' if nm in minus else 'in neither'}")
            ws = S.walks_to(predR, t, S.WALK_CAP)
            for w in ws:
                cols = [x for x, _, _ in w]
                notes = []
                for x in cols:
                    if S.v3(x) >= v:
                        b = tower_base(x, v)
                        if b is not None:
                            Y = 6 * x
                            carries = [q for q in (6 * t - 1, 6 * t + 1) if (Y - 1) % q == 0 or (Y + 1) % q == 0]
                            notes.append(f"{x} = T^{v}(6 * {b}) / 6, carries {carries if carries else 'no member'}")
                            if carries and x != t:
                                tp_any = True
                pr(f"    walk {' -> '.join(map(str, cols))} (levels {', '.join(str(S.v3(x)) for x in cols)}): level-{v} "
                   f"tower points on it: {'; '.join(notes) if notes else 'none'}")
        rows.append((n, k, targets, wsc, wse, wl, own_any, tp_any))
        pr("")
    pr("## Summary")
    pr("| n | k | nearest landings (own window) | WS columns, exceptions | WL | own base carries a member | a tower point on a walk carries a member |")
    pr("|---|---|---|---|---|---|---|")
    for n, k, targets, wsc, wse, wl, own, tp in rows:
        tl = ", ".join(f"{t} ({'yes' if in_window(t) else 'no'})" for t in targets)
        pr(f"| {n} | {k} | {tl} | {wsc}, {wse} | {'holds' if wl else 'FALSE'} | {'yes' if own else 'no'} | "
           f"{'yes' if tp else 'no'} |")


def wide():
    lines = []
    tot_ws = tot_wse = 0
    hyp = hold = 0
    fails = []
    for n in range(1, 3001):
        if n % 300 == 0:
            S._fac.clear()
            S._prime.clear()
        c0, distR, predR, deepR, deepD = nearest(n, 1)
        wsc, wse = ws_check(distR, 1)
        tot_ws += wsc
        tot_wse += wse
        if deepR and not deepD:
            hyp += 1
            dmin = min(distR[c] for c in deepR)
            targets = sorted(c for c in deepR if distR[c] == dmin)
            wl = any(in_window(t) for t in targets)
            hold += wl
            tl = ", ".join(f"{t} (level {S.v3(t)}, {'in' if in_window(t) else 'out'})" for t in targets)
            lines.append(f"| {n} | {dmin} | {tl} | {'holds' if wl else 'FALSE'} |")
            if not wl:
                fails.append(n)
    head = ["# Session 147, wide check at level 1, bases 1..3000 (session147a.py wide)", "",
            f"WS over all 3,000 trees: {tot_ws} columns of level >= 1 with both members below F_1^2 = 289, "
            f"exceptions {tot_wse}.",
            f"WL hypothesis set (twin column of level >= 1 in R_1(n), none in D_1(n)): {hyp} bases; WL holds at {hold}, "
            f"FALSE at {hyp - hold}" + (f": {', '.join(map(str, fails))}" if fails else ""), "",
            "| n | distance | nearest landings (level, own window) | WL |", "|---|---|---|---|"]
    open(DIR + "session147a_wide.txt", "w", encoding="utf-8").write("\n".join(head + lines) + "\n")


if __name__ == "__main__":
    {"gate": gate, "wide": wide}[sys.argv[1]]()
