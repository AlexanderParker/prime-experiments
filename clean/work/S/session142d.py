"""Session 142, follow-up checks on session142b.py (imports its functions; no new definitions).

1. The 230 keep-only bases: how many have a prime leg (a prime leg's slot is minus the other leg, so its kept steps
   are the other leg's rows); the mirror meeting counted again without the prime leg's walks.
2. Reach of 17, 19, 71, 73 from level-1 rows, n <= 3000, split into: by the twin partner as a row, and by any other
   row.
3. The class 41 mod 71 (no reaching base among its 42 bases <= 3000): the least base in that class with a row
   reaching 71, built by CRT from the partner 73 and from the least non-partner row reaching 71.
"""
import sys

sys.path.insert(0, "C:/dev/clean/work/S")
from sympy import isprime  # noqa: E402

import session142b as s  # noqa: E402

OUT = "C:/dev/clean/work/S/session142d_out.txt"


def main():
    out = []
    pr = out.append
    pr("# Session 142, follow-up checks (session142d.py)")
    pr("")
    B = []
    for n in range(1, s.NMAX + 1):
        legtwin, rt, ks, rows, K, edges = s.classify(n, 1)
        if not rt and ks:
            B.append(n)
    pl = []
    meet_all = meet_np = 0
    meet_np_list = []
    for n in B:
        Lm, Lp = s.legs(n, 1)
        prime_legs = [L for L in (Lm, Lp) if isprime(L)]
        if prime_legs:
            pl.append(n)
        cols = {"-": set(), "+": set()}
        for r, sg in s.rows_of(n, 1):
            if r in prime_legs:
                continue
            for w in s.walks_from(r, 1):
                if len(w) > 1:
                    cols[sg].add(abs(s.col(w[-1])))
        both = cols["-"] & cols["+"]
        if both:
            meet_np += 1
            meet_np_list.append((n, sorted(both)))
    pr("## 1. The 230 keep-only bases")
    pr(f"keep-only bases: {len(B)}; with a prime leg: {len(pl)}")
    pr(f"common twin column reached from both legs, walks from a prime leg left out: {meet_np} of {len(B)}: "
       + ", ".join(f"{n} {z}" for n, z in meet_np_list))
    pr("")
    pr("## 2. Reach of q from the level-1 rows, n <= 3000, split by the reaching row")
    pr("| q | partner | bases with the partner as a row | bases reached by another row | bases reached in all |")
    pr("|---|---|---|---|---|")
    least = {}
    for q, qq in ((17, 19), (19, 17), (71, 73), (73, 71)):
        part = other = allr = 0
        for n in range(1, s.NMAX + 1):
            rows = [r for r, _ in s.rows_of(n, 1)]
            a = qq in rows
            b = any(r not in (q, qq) and s.slot(r) % q == 0 for r in rows)
            part += a
            other += b
            allr += a or b
        pr(f"| {q} | {qq} | {part} | {other} | {allr} |")
        # least prime r >= 5, r != q, qq, depth >= 1, with q | slot(r)
        r = 5
        while True:
            if isprime(r) and r not in (q, qq) and s.depth(r) >= 1 and s.slot(r) % q == 0:
                break
            r += 1
        least[q] = r
    pr("least non-partner prime of depth >= 1 whose slot holds q: "
       + ", ".join(f"{q}: {least[q]} (slot {s.slot(least[q])} = {s.fstr(s.slot(least[q]))})" for q in least))
    pr("")
    pr("## 3. The class 41 mod 71")
    for p in (73, least[71]):
        cl = [c for c in range(p) if any(L % p == 0 for L in s.legs(c if c else p, 1))]
        pr(f"classes n mod {p} with {p} a row of level 1: {cl} ({len(cl)} classes)")
        n = 41
        while not any(L % p == 0 for L in s.legs(n, 1)):
            n += 71
        legtwin, rt, ks, rows, K, edges = s.classify(n, 1)
        reach = [r for r, _ in rows if r != 71 and s.slot(r) % 71 == 0]
        pr(f"least n = 41 mod 71 with {p} a row: n = {n}; rows {sorted(r for r, _ in rows)}; rows reaching 71: {reach}")
    pr("")
    pr("## 4. The excess reach where q divides a leg, read through the cofactor column (K82 opposite_slot)")
    pr("For n with q | one leg L, a row r of the other leg L' with r* (1 - 6t) = L'* reaches q exactly when q | t.")
    pr("| q | bases with q dividing a leg | reached by a row of the other leg | of these, by a prime other leg (t = 0) "
       "| by a row with q dividing t, t != 0 | other reaches | K82 exceptions |")
    pr("|---|---|---|---|---|---|---|")
    for q in (17, 19, 71, 73):
        nb = ro = rp = rt = oth = exc = 0
        for n in range(1, s.NMAX + 1):
            Lm, Lp = s.legs(n, 1)
            if Lm % q and Lp % q:
                continue
            nb += 1
            other = Lm if Lp % q == 0 else Lp
            rows_o = [r for r, _ in s.fac(other) if r >= 5]
            rows_all = [r for r, _ in s.rows_of(n, 1)]
            hit_o = False
            for r in rows_o:
                Ls = s.rstar(other)
                t = (1 - Ls // s.rstar(r)) // 6
                assert s.rstar(r) * (1 - 6 * t) == Ls
                reach = s.slot(r) % q == 0
                if reach != (t % q == 0):
                    exc += 1
                if reach:
                    hit_o = True
                    if t == 0:
                        rp += 1
                    else:
                        rt += 1
            ro += hit_o
            if any(r not in rows_o and r != q and s.slot(r) % q == 0 for r in rows_all) and not hit_o:
                oth += 1
        pr(f"| {q} | {nb} | {ro} | {rp} | {rt} | {oth} | {exc} |")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
