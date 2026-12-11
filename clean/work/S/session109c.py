"""Session 109, C: the edge condition prime by prime over r (P3, P4, P5).

For a twin base n <= 300 and a twin gear q = 6n' + eps <= 10^6 above 6n + 2 with 3 | n' and the half
((36n^2 - 4 | q) = eps), torus order N = 6n'. Part l^e (l^e exactly dividing r = n' / 3^a): u^(N / l^e) = 1, read as
V_(N / l^e)(6n) = 2 mod q (u^m = 1 iff V_m = 2). Edge: the orbit of 6n reaches +-1 at a level 1..a."""
from sympy import isprime, factorint

LIM = 10 ** 6
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def v3(x):
    v = 0
    while x % 3 == 0:
        x //= 3
        v += 1
    return v


def lucV(P, m, q):
    if m == 0:
        return 2 % q
    a, b = 2 % q, P % q
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - P) % q, (b * b - 2) % q
        else:
            a, b = (a * a - 2) % q, (a * b - P) % q
    return a


sieve = bytearray([1]) * (LIM + 3)
sieve[0] = sieve[1] = 0
for i in range(2, int((LIM + 2) ** 0.5) + 1):
    if sieve[i]:
        sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
members = []
for q in range(5, LIM + 1):
    if not sieve[q]:
        continue
    if q % 6 == 5 and sieve[q + 2]:
        members.append((q, -1, (q + 1) // 6))
    elif q % 6 == 1 and sieve[q - 2]:
        members.append((q, 1, (q - 1) // 6))
bases = [n for n in range(1, 301) if isprime(6 * n - 1) and isprime(6 * n + 1)]
squares = [1, 5, 33, 40]
watch = [103, 170, 172]

p4_pairs = p4_mis = 0
kinds = {n: {"odd": [], "0mod4": [], "2mod4": []} for n in squares}
w_cand = {n: 0 for n in watch}
w_two_ok_fail = {n: 0 for n in watch}
w_first = {n: {} for n in watch}
for n in bases:
    X = 6 * n
    for (q, eps, n2) in members:
        if q <= X + 2:
            continue
        a = v3(n2)
        if a == 0:
            continue
        chi = pow((36 * n * n - 4) % q, (q - 1) // 2, q)
        if (chi == 1) != (eps == 1):
            continue
        r = n2 // 3 ** a
        N = 6 * n2
        parts = {l: e for l, e in factorint(r).items()}
        hold = {l: lucV(X, N // l ** e, q) == 2 for l, e in parts.items()}
        y = X % q
        edge = False
        for _ in range(a):
            y = (y * y * y - 3 * y) % q
            if y == 1 or y == q - 1:
                edge = True
                break
        p4_pairs += 1
        if edge != all(hold.values()):
            p4_mis += 1
        if edge and n in kinds:
            k = "odd" if r % 2 else ("0mod4" if r % 4 == 0 else "2mod4")
            kinds[n][k].append((q, r))
        if n in w_cand:
            w_cand[n] += 1
            if hold.get(2, True) and not all(hold.values()):
                w_two_ok_fail[n] += 1
                first = min(l for l, h in hold.items() if not h)
                w_first[n][first] = w_first[n].get(first, 0) + 1
say(f"P4 split: pairs (base, candidate gear) {p4_pairs}; edge iff every prime-power part holds: mismatches {p4_mis}")
for n in squares:
    say(f"P3 square base n={n}: collecting gears by r: odd {kinds[n]['odd'][:6]} ({len(kinds[n]['odd'])}), "
        f"0 mod 4 {kinds[n]['0mod4'][:6]} ({len(kinds[n]['0mod4'])}), 2 mod 4 {len(kinds[n]['2mod4'])}")
tc = sum(w_cand.values())
tf = sum(w_two_ok_fail.values())
say(f"P5 bases {watch}: candidates {tc}; 2-part holds and a part at l >= 5 fails: {tf}, share {tf / tc:.3f}")
for n in watch:
    top = sorted(w_first[n].items())[:8]
    say(f"  n={n}: candidates {w_cand[n]}, 2-part ok and l >= 5 fails {w_two_ok_fail[n]}; least failing l: {top}")
with open("session109c_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
