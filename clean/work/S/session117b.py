"""Session 117b: the 104 same-level reached targets of session117.py. A target d of a row x (d | 1 + 6x) that divides a
leg of the same level is a row of that leg. Other leg: K58 cross_arrow_N says d | Y -+ 1 (other leg) iff d | t (the
row's cofactor column). Same leg: d divides the row's cofactor c. Checked here on every such pair."""
from sympy import isprime, factorint

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
other = same = exc = 0
for n in bases:
    X = 6 * n
    A, B = 3 * n + 1, 3 * n - 1
    Y = X
    for k in (1, 2):
        Y = T(Y)
        for side, leg, Ls, oleg in (('-', Y - 1, 1 - Y, Y + 1), ('+', Y + 1, Y + 1, Y - 1)):
            for q in factorint(leg):
                ps = q if q % 6 == 1 else -q
                c = Ls // ps
                t = (1 - c) // 6
                if abs(2 - ps) <= 1 or isprime(abs(2 - ps)):
                    continue
                for d in factorint(abs(2 - ps)):
                    if d < 5 or A % d == 0 or B % d == 0:
                        continue
                    if oleg % d == 0:
                        other += 1
                        exc += (t % d != 0)
                    if leg % d == 0 and d != q:
                        same += 1
                        exc += (c % d != 0)
say(f"targets of composite mirror slots that divide the other leg of the same level: {other}")
say(f"targets that are another row of the same leg: {same}")
say(f"other leg: d | t (K58 cross_arrow_N); same leg: d | c. Exceptions: {exc}")
with open("session117b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
