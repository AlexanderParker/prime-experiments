"""Session 119b: the capped level-4 legs of the 6 bases without an edge (38 +-, 137 -, 170 +, 172 -, 213 +-).
Each leg is first run through FLINT factor_smooth(64) (as in S118b), then the composite remainder through
factor_smooth at 80, 96, 112 and 128 bits, one stage after another. Each stage's result is appended to
session119b_out.txt as it finishes; a leg whose last stage did not finish keeps the cap printed at its last finished
stage. Every prime found is checked as a row (81 | y) and for a prime mirror slot above R = 6n + 2."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from sympy import isprime

OUT = "session119b_out.txt"


def T(x):
    return x ** 3 - 3 * x


def say(s):
    with open(OUT, "a") as f:
        f.write(s + "\n")


def describe(n, p):
    ps = p if p % 6 == 1 else -p
    mp = isprime(abs(2 - ps))
    ok = (1 - ps) // 6 % 81 == 0
    name = str(p) if p < 10 ** 20 else f"{len(str(p))}-digit prime"
    edge = mp and p > 6 * n + 2
    return f"{name}{' [mirror prime]' if mp else ''}{'' if ok else ' [column exception]'}{' [EDGE]' if edge else ''}"


def run(args):
    import flint
    n, side = args
    Y = T(T(T(T(6 * n))))
    leg = Y - 1 if side == '-' else Y + 1
    found = []
    rest = leg
    for bits in (64, 80, 96, 112, 128):
        t0 = time.time()
        fs = [(int(p), int(e)) for p, e in flint.fmpz(rest).factor_smooth(bits)]
        new = []
        rest = 1
        for p, e in fs:
            if isprime(p):
                new.append(p)
            else:
                rest *= p ** e
        found += new
        cap = "complete" if rest == 1 else f"CAP: {len(str(rest))}-digit composite"
        say(f"n = {n} leg {side}, stage {bits} bits ({round(time.time() - t0, 1)} s): rows so far "
            f"{', '.join(describe(n, p) for p in sorted(found))}; remainder {cap}")
        if rest == 1:
            break
    return n, side


if __name__ == "__main__":
    open(OUT, "w").close()
    say("level 4, capped legs of the 6 bases; FLINT factor_smooth by stages")
    jobs = [(38, '+'), (38, '-'), (137, '-'), (170, '+'), (172, '-'), (213, '+'), (213, '-')]
    with ProcessPoolExecutor(max_workers=7) as ex:
        for fu in as_completed([ex.submit(run, a) for a in jobs]):
            n, side = fu.result()
            say(f"n = {n} leg {side}: all stages finished")
