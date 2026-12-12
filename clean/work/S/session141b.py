"""Session 141: the keep tree of a base (walks from the leg column kept on the lattice of the level).

Trees (n, k): n = 1..12 at k = 1, 2, and (n, k) = (34, 1), (2600, 1).
Rows: prime factors of the composite legs T^k(6n) -+ 1. From a prime p the walk steps to a gear of its slot 2 - p*;
it ends when the slot is prime (p's column is a twin column, of level depth(p)).
  floor step: gear >= F_k (column above the floor of level k);  kept step: gear of depth >= k.
  floorSink: some floor walk from a row ends;  keepSink: some kept walk from a row ends;
  rowTwin: some row has a prime slot;  H: the greatest end level over all walks from the rows.
KS3: at every kept step p -> g whose cofactor |s| / g is not 1, F_k * g <= |s|.
Every factorization is complete (sympy factorint, no cap).
"""
from functools import lru_cache

from sympy import factorint, isprime

OUT = "C:/dev/clean/work/S/session141b_out.txt"


def Fk(k):
    return 6 * 3 ** k - 1


def depth(a):
    m = a * a - 1
    v = 0
    while m % 3 == 0:
        m //= 3
        v += 1
    return v - 1


def rstar(r):
    return r if r % 6 == 1 else -r


def slot(r):
    return 2 - rstar(r)


def tc(x):
    return x * x * x - 3 * x


@lru_cache(maxsize=None)
def gears(n):
    return tuple(sorted(factorint(abs(n)).keys()))


@lru_cache(maxsize=None)
def twin(p):
    return isprime(abs(slot(p)))


@lru_cache(maxsize=None)
def max_end(p):
    if twin(p):
        return depth(p)
    return max(max_end(g) for g in gears(slot(p)))


KS3 = [0, 0]


@lru_cache(maxsize=None)
def ends(p, k, mode):
    """Set of end primes (primes with a prime slot) reachable from p by steps of the given mode."""
    if twin(p):
        return frozenset([p])
    s = slot(p)
    out = set()
    for g in gears(s):
        if mode == "floor" and g < Fk(k):
            continue
        if mode == "keep":
            if depth(g) < k:
                continue
            if abs(s) != g:
                KS3[0] += 1
                if Fk(k) * g > abs(s):
                    KS3[1] += 1
        out |= ends(g, k, mode)
    return frozenset(out)


def main():
    out = []
    pr = out.append
    pr("# Session 141: the keep tree of a base")
    pr("")
    trees = [(n, k) for k in (1, 2) for n in range(1, 13)] + [(34, 1), (2600, 1)]
    res = {}
    for (n, k) in trees:
        Y = 6 * n
        for _ in range(k):
            Y = tc(Y)
        legs = [Y - 1, Y + 1]
        legtwin = isprime(Y - 1) and isprime(Y + 1)
        rows = sorted({p for L in legs if not isprime(L) for p in gears(L)})
        fl = set().union(*[ends(p, k, "floor") for p in rows]) if rows else set()
        kp = set().union(*[ends(p, k, "keep") for p in rows]) if rows else set()
        rt = [p for p in rows if twin(p)]
        H = max(max_end(p) for p in rows) if rows else None
        res[(n, k)] = (legtwin or bool(fl), legtwin or bool(kp), legtwin or bool(rt))
        pr(f"## (n, k) = ({n}, {k}): legs {Y - 1} = {dict(factorint(Y - 1))}, {Y + 1} = {dict(factorint(Y + 1))}")
        pr(f"leg column twin: {legtwin}; rows ({len(rows)}): " + ", ".join(f"{p}({depth(p)})" for p in rows))
        pr(f"rows with a prime slot: " + (", ".join(f"{p} (slot {slot(p)}, level {depth(p)})" for p in rt) or "none"))
        pr(f"floor ends ({len(fl)}): " + (", ".join(f"{p}(level {depth(p)}, pair {sorted([abs(p), abs(slot(p))])})" for p in sorted(fl)) or "none"))
        pr(f"kept ends ({len(kp)}): " + (", ".join(f"{p}(level {depth(p)}, pair {sorted([abs(p), abs(slot(p))])})" for p in sorted(kp)) or "none"))
        pr(f"H (greatest end level of any walk from the rows): {H}")
        pr(f"floorSink {res[(n, k)][0]}, keepSink {res[(n, k)][1]}, rowTwin {res[(n, k)][2]}")
        pr("")
    pr("## Summary")
    pr("")
    pr("| n | k | floorSink | keepSink | rowTwin |")
    pr("|---|---|---|---|---|")
    for (n, k) in trees:
        f, kk, r = res[(n, k)]
        pr(f"| {n} | {k} | {f} | {kk} | {r} |")
    pr("")
    gate_true = [t for t in trees if res[t][0]]
    gate_false = [t for t in trees if not res[t][0]]
    pr(f"KS0: floorSink false at {gate_false}; true at {len(gate_true)} trees")
    ks1 = [t for t in trees if res[t][0] != res[t][1]]
    pr(f"KS1: trees with keepSink != floorSink: {ks1}")
    ks2 = [t for t in trees if res[t][1] and not res[t][2]]
    ks2b = [t for t in trees if res[t][1] != res[t][2]]
    pr(f"KS2: trees with keepSink and no row of a prime slot: {ks2}; keepSink != rowTwin: {ks2b}")
    pr(f"KS3: kept steps with a cofactor other than 1: {KS3[0]}, exceptions to F_k * g <= |s|: {KS3[1]}")
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[-(len(trees) + 10):]))


if __name__ == "__main__":
    main()
