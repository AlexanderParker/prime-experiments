"""Session 116b: complete the 20 capped level-3 cofactors of S115 with FLINT (fmpz.factor: trial, ECM, quadratic
sieve), and read level 4 of bases 30 and 172 with FLINT's ECM-smooth search (factor_smooth, 64 bits), caps printed.
Each cofactor runs in its own process; finished results are appended to session116b_out.txt as they come."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from sympy import isprime, factorint

OUT = "session116b_out.txt"


def say(s):
    print(s, flush=True)
    with open(OUT, "a") as f:
        f.write(s + "\n")


def T(x):
    return x ** 3 - 3 * x


def full(c):
    import flint
    t0 = time.time()
    fs = [(int(p), int(e)) for p, e in flint.fmpz(c).factor()]
    return c, fs, round(time.time() - t0, 1)


def smooth(args):
    import flint
    n, side, leg = args
    t0 = time.time()
    fs = [(int(p), int(e)) for p, e in flint.fmpz(leg).factor_smooth(64)]
    return n, side, leg, fs, round(time.time() - t0, 1)


if __name__ == "__main__":
    open(OUT, "w").close()
    bases = [18, 30, 38, 70, 87, 103, 110, 137, 138, 143, 170, 172, 182, 192, 213, 217, 238, 247]
    LIM = 10 ** 7
    jobs = []
    legs = {}
    for n in bases:
        Y3 = T(T(T(6 * n)))
        for side, leg in (('-', Y3 - 1), ('+', Y3 + 1)):
            f = factorint(leg, limit=LIM)
            legs[(n, side)] = f
            for c in f:
                if not isprime(c):
                    jobs.append((n, side, c))
    say(f"level-3 composite cofactors after factorint limit {LIM}: {len(jobs)}")
    done = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(full, c): (n, side) for (n, side, c) in jobs}
        for fu in as_completed(futs):
            n, side = futs[fu]
            c, fs, sec = fu.result()
            done[(n, side, c)] = fs
            say(f"  n = {n} leg {side}: {len(str(c))}-digit cofactor = "
                f"{' * '.join(str(p) + ('^' + str(e) if e > 1 else '') for p, e in fs)}  ({sec} s)")
    say("level-3 rows of the 18 bases after completion: new edges (row prime, mirror slot prime, row above R):")
    edges = []
    for n in bases:
        for side in ('-', '+'):
            primes = []
            for c, e in legs[(n, side)].items():
                if isprime(c):
                    primes.append(c)
                else:
                    primes += [p for p, _ in done[(n, side, c)]]
            for q in primes:
                ps = q if q % 6 == 1 else -q
                if (1 - ps) // 6 % 27:
                    say(f"  column law exception at n = {n}, row {q}")
                if q > 6 * n + 2 and isprime(abs(2 - ps)):
                    edges.append((n, side, q))
    say(f"  all level-3 edges of the 18 bases: {len(edges)} at {len({e[0] for e in edges})} bases: {edges}")
    say(f"  bases with no level-3 edge: {[n for n in bases if n not in {e[0] for e in edges}]}")

    say("level 4 of bases 30 and 172, FLINT factor_smooth(64): factors found, then the remaining cofactor")
    l4 = []
    for n in (30, 172):
        Y4 = T(T(T(T(6 * n))))
        l4 += [(n, '-', Y4 - 1), (n, '+', Y4 + 1)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fu in as_completed([ex.submit(smooth, a) for a in l4]):
            n, side, leg, fs, sec = fu.result()
            parts = []
            for p, e in fs:
                if isprime(p):
                    ps = p if p % 6 == 1 else -p
                    mp = isprime(abs(2 - ps))
                    parts.append(f"{p if p < 10 ** 20 else str(len(str(p))) + '-digit prime'}"
                                 f"{'^' + str(e) if e > 1 else ''}{' [mirror prime]' if mp else ''}"
                                 f"{' [column ok]' if (1 - ps) // 6 % 81 == 0 else ' [column exception]'}")
                else:
                    parts.append(f"CAP: {len(str(p))}-digit composite")
            say(f"  n = {n} leg {side} ({len(str(leg))} digits): {' * '.join(parts)}  ({sec} s)")
