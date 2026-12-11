"""Session 118b: level 4 of the 10 bases with no edge at levels 1..3 (38, 70, 87, 110, 137, 138, 170, 172, 213, 247).
FLINT factor_smooth(64) on each leg T^4(6n) -+ 1; the primes found are rows (81 | y checked). A prime row above
R = 6n + 2 whose mirror slot |2 - q*| is prime is an edge. A composite remainder is printed as a CAP with its digit
count. Results are appended to session118b_out.txt as they come."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from sympy import isprime

OUT = "session118b_out.txt"


def say(s):
    print(s, flush=True)
    with open(OUT, "a") as f:
        f.write(s + "\n")


def T(x):
    return x ** 3 - 3 * x


def smooth(args):
    import flint
    n, side, leg = args
    t0 = time.time()
    fs = [(int(p), int(e)) for p, e in flint.fmpz(leg).factor_smooth(64)]
    return n, side, leg, fs, round(time.time() - t0, 1)


if __name__ == "__main__":
    open(OUT, "w").close()
    bases = [38, 70, 87, 110, 137, 138, 170, 172, 213, 247]
    jobs = []
    for n in bases:
        Y4 = T(T(T(T(6 * n))))
        jobs += [(n, '-', Y4 - 1), (n, '+', Y4 + 1)]
    say("level 4, FLINT factor_smooth(64): rows found, then the remaining cofactor (CAP if composite)")
    edges = []
    res = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fu in as_completed([ex.submit(smooth, a) for a in jobs]):
            res.append(fu.result())
    res.sort(key=lambda r: (r[0], r[1]))
    for n, side, leg, fs, sec in res:
        parts = []
        for p, e in fs:
            if isprime(p):
                ps = p if p % 6 == 1 else -p
                mp = isprime(abs(2 - ps))
                ok = (1 - ps) // 6 % 81 == 0
                if mp and p > 6 * n + 2:
                    edges.append((n, side, p, (p + 1) // 6 if p % 6 == 5 else (p - 1) // 6))
                name = str(p) if p < 10 ** 20 else f"{len(str(p))}-digit prime"
                parts.append(f"{name}{'^' + str(e) if e > 1 else ''}{' [mirror prime]' if mp else ''}"
                             f"{'' if ok else ' [column exception]'}")
            else:
                parts.append(f"CAP: {len(str(p))}-digit composite")
        say(f"  n = {n} leg {side} ({len(str(leg))} digits): {' * '.join(parts)}  ({sec} s)")
    say(f"level-4 edges found: {len(edges)} at {len({e[0] for e in edges})} bases: {edges}")
    say(f"bases with no level-4 edge among the rows found: {[n for n in bases if n not in {e[0] for e in edges}]}")
