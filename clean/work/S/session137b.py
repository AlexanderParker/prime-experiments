"""Session 137: the slot law, checked on the rows of bases n = 1..12.

Rows: primes 5 <= r < 3,000,000 with T^k(6n) = +-1 mod r for some k = 1..14 (iterating T(x) = x^3 - 3x modulo r;
no factoring of legs). Leg + when T^k(X) = -1 mod r (r | T^k(X) + 1), leg - when T^k(X) = 1 mod r.
Side e = +1 if r = 1 mod 6, -1 if r = 5 mod 6; r* = e r; slot s = 2 - r*.

Checks:
  C2  the leg law: (X+2|r) = 1, (X-2|r) = (-3|r) on leg +; (X+2|r) = (3|r), (X-2|r) = (-1|r) on leg -;
      the slot law: for every prime g >= 5 dividing s, (g|r) = (2|g) if g = 1 mod 4, (2|g) chi4(r*) if g = 3 mod 4.
  C3  the classes (leg, side, r mod 8) allowed for a gear g in the slot, predicted from X + 2 and X - 2 alone
      (`allowed`), against the rows; the closed cells (n, g, side) and leg cells (n, g, leg) for g = 5..23.
  C5  the lower-leg characters (T^j(X) +- 1 | r) for rows of level k >= 2 and j = 0..k-1, by class (leg, side,
      r mod 4, k - j, sign).
"""
from collections import defaultdict

import numpy as np
from sympy import factorint, primerange

LIMIT = 3_000_000
KMAX = 14
GEARS = [5, 7, 11, 13, 17, 19, 23]


def leg_sym(a, r):
    a %= r
    if a == 0:
        return 0
    v = pow(a, (r - 1) // 2, r)
    return 1 if v == 1 else -1


def chi4(m):
    return 1 if m % 4 == 1 else -1


def two_char(c):
    return 1 if c % 8 in (1, 7) else -1


def sqfree(m):
    f = factorint(abs(m))
    return {p: e % 2 for p, e in f.items() if e % 2 == 1}


def allowed(n, g):
    """Classes (leg, side, r mod 8) a row with g in its slot can occupy, from the leg law and the slot law, using
    only X + 2 and X - 2 whose odd part is 1 or g (otherwise that number gives no condition)."""
    X = 6 * n
    out = set()
    A = sqfree(X + 2)
    B = sqfree(X - 2)
    for leg in (1, -1):
        for e in (1, -1):
            for c in (1, 3, 5, 7):
                m1 = chi4(c)            # (-1|r)
                t2 = two_char(c)        # (2|r)
                m3 = e                  # (-3|r)
                p3 = e * m1             # (3|r) = chi4(r*)
                gr = two_char(g) * ((e * m1) if g % 4 == 3 else 1)   # (g|r) by the slot law
                needA = 1 if leg == 1 else p3
                needB = m3 if leg == 1 else m1
                ok = True
                for D, need in ((A, needA), (B, needB)):
                    odd = [p for p in D if p != 2]
                    val = t2 if 2 in D else 1
                    if odd == []:
                        pass
                    elif odd == [g]:
                        val *= gr
                    else:
                        continue
                    if val != need:
                        ok = False
                if ok:
                    out.add((leg, e, c))
    return out


def main():
    out = []
    pr = out.append
    primes = np.array(list(primerange(5, LIMIT)), dtype=np.int64)
    totals = defaultdict(int)
    lower = defaultdict(lambda: [0, 0])
    exc_leg = exc_slot = 0
    slot_tests = 0
    cell_exc = 0
    summary = []
    for n in range(1, 13):
        X = 6 * n
        x = X % primes
        rows = []
        for k in range(1, KMAX + 1):
            x = ((x * x) % primes * x - 3 * x) % primes
            hit_minus = primes[x == 1]
            hit_plus = primes[x == primes - 1]
            for r in hit_plus:
                rows.append((int(r), k, 1))
            for r in hit_minus:
                rows.append((int(r), k, -1))
        rows.sort()
        A = sqfree(X + 2)
        B = sqfree(X - 2)
        pr(f"## base n = {n}, X = {X}: X - 2 = {X - 2} = {factorint(X - 2)}, X + 2 = {X + 2} = {factorint(X + 2)}; "
           f"square-free parts: X + 2 -> {sorted(A)}, X - 2 -> {sorted(B)}; base gears: "
           f"{sorted(p for p in set(factorint(X - 2)) | set(factorint(X + 2)) if p >= 5)}")
        pr(f"rows below {LIMIT} at levels 1..{KMAX}: {len(rows)}")
        pr("| r | level | leg | side | r mod 8 | slot s | slot factored | (X+2\\|r) | (X-2\\|r) | leg law |")
        pr("|---|---|---|---|---|---|---|---|---|---|")
        cells = defaultdict(int)
        legcells = defaultdict(int)
        allow = {g: allowed(n, g) for g in GEARS}
        for (r, k, leg) in rows:
            e = 1 if r % 6 == 1 else -1
            rs = e * r
            s = 2 - rs
            fs = factorint(abs(s))
            ap, am = leg_sym(X + 2, r), leg_sym(X - 2, r)
            if leg == 1:
                okl = (ap == 1 and am == leg_sym(-3, r))
            else:
                okl = (ap == leg_sym(3, r) and am == leg_sym(-1, r))
            if not okl:
                exc_leg += 1
            for g in fs:
                if g < 5 or g == r:
                    continue
                slot_tests += 1
                pred = two_char(g) * (chi4(rs) if g % 4 == 3 else 1)
                if leg_sym(g, r) != pred:
                    exc_slot += 1
                if g in GEARS:
                    cells[(g, e)] += 1
                    legcells[(g, leg)] += 1
                    if (leg, e, r % 8) not in allow[g]:
                        cell_exc += 1
            # lower-leg characters
            if k >= 2:
                y = X % r
                for j in range(0, k):
                    for sg in (1, -1):
                        lower[(leg, e, r % 4, k - j, sg)][0 if leg_sym(y + sg, r) == 1 else 1] += 1
                    y = (y * y % r * y - 3 * y) % r
            fstr = " * ".join(f"{p}^{q}" if q > 1 else str(p) for p, q in sorted(fs.items()))
            pr(f"| {r} | {k} | {'+' if leg == 1 else '-'} | {'+' if e == 1 else '-'} | {r % 8} | {s} | {fstr} | "
               f"{ap} | {am} | {'ok' if okl else 'EXCEPTION'} |")
        pr("")
        pr("cells: rows with gear g in the slot, by side and by leg; closure predicted from X + 2 and X - 2:")
        pr("| g | side + | side - | leg + | leg - | allowed classes (leg, side, r mod 8) | predicted closed |")
        pr("|---|---|---|---|---|---|---|")
        for g in GEARS:
            al = allow[g]
            closed = []
            for e in (1, -1):
                if not any(c[1] == e for c in al):
                    closed.append(f"side {'+' if e == 1 else '-'}")
            for leg in (1, -1):
                if not any(c[0] == leg for c in al):
                    closed.append(f"leg {'+' if leg == 1 else '-'}")
            alstr = "all 16" if len(al) == 16 else " ".join(
                f"({'+' if a else '-'}{'+' if b == 1 else '-'}{c})" for a, b, c in sorted(al, key=lambda t: (-t[0], -t[1], t[2]))
                for a in [a == 1])
            pr(f"| {g} | {cells[(g, 1)]} | {cells[(g, -1)]} | {legcells[(g, 1)]} | {legcells[(g, -1)]} | {alstr} | "
               f"{', '.join(closed) if closed else '-'} |")
            for c in closed:
                totals[(n, g, c)] = 1
        pr("")
        summary.append((n, len(rows)))
    print("# Session 137: the slot law on the rows of bases 1..12")
    print()
    print("rows per base:", summary)
    print("leg law exceptions:", exc_leg, "of", sum(s for _, s in summary), "rows")
    print("slot law tests (row, prime g >= 5 in the slot):", slot_tests, "; exceptions:", exc_slot)
    print("rows with a gear 5..23 in the slot outside its predicted allowed classes:", cell_exc)
    print("predicted closed cells (n, g, side / leg), g = 5..23:", sorted(totals))
    print()
    print("lower-leg characters (T^j(X) + sg | r), rows of level k >= 2, by (leg, side, r mod 4, k - j, sg):"
          " [count +1, count -1]; classes with 8 or more rows that are constant are marked")
    const = 0
    for key in sorted(lower):
        a, b = lower[key]
        mark = ""
        if a + b >= 8 and (a == 0 or b == 0):
            mark = "  CONSTANT"
            const += 1
        print(f"  leg {'+' if key[0] == 1 else '-'} side {'+' if key[1] == 1 else '-'} r%4={key[2]} d={key[3]} "
              f"sg={'+' if key[4] == 1 else '-'}: {a}, {b}{mark}")
    print("constant classes with 8 or more rows:", const)
    print()
    print("\n".join(out))


if __name__ == "__main__":
    main()
