"""Session 108: the basin of a twin gear. Checks P2-P7 of the pre-registration.

Twin gear q = 6n' + eps, n' = 3^a r (3 not dividing r). Base n with neighbors L = 6n - 2, R = 6n + 2.
Edge n -> n' through q: the orbit of 6n under T mod q reaches +-1 at some level k >= 1."""
from sympy import isprime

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


def leg(x, q):
    x %= q
    if x == 0:
        return 0
    return 1 if pow(x, (q - 1) // 2, q) == 1 else -1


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
without = [30, 33, 100, 103, 137, 143, 170, 172, 242, 247]
say(f"twin members q <= 10^6: {len(members)}; twin bases n <= 300: {len(bases)}")


def edge(n, q, a):
    y = 6 * n % q
    for _ in range(a):
        y = (y * y * y - 3 * y) % q
        if y == 1 or y == q - 1:
            return True
    return False


edges = 0
p2 = 0
p3_pairs = p3_mis = 0
r1_pairs = r1_mis = 0
cand = {n: 0 for n in without}
fail2 = {n: 0 for n in without}
reven_cand = {n: 0 for n in without}
reven_Rplus = {n: 0 for n in without}
for n in bases:
    L, R = 6 * n - 2, 6 * n + 2
    for (q, eps, n2) in members:
        if q <= R:
            continue
        a = v3(n2)
        if a == 0:
            continue
        r = n2 // 3 ** a
        e = edge(n, q, a)
        cl, cr = leg(L, q), leg(R, q)
        if e:
            edges += 1
            if r % 2 == 0:
                if not (cr == 1 and cl == eps):
                    p2 += 1
            elif cl * cr != eps:
                p2 += 1
        if r == 2:
            p3_pairs += 1
            if e != (cr == 1 and cl == eps):
                p3_mis += 1
        if r == 1:
            r1_pairs += 1
            if e != (cl * cr == eps):
                r1_mis += 1
        if n in cand and cl * cr == eps:
            cand[n] += 1
            if r % 2 == 0:
                reven_cand[n] += 1
                if cr == 1:
                    reven_Rplus[n] += 1
                else:
                    fail2[n] += 1
say(f"edges recounted: {edges}")
say(f"P2 neighbor law on the edges (r even: (R|q) = 1 and (L|q) = eps; r odd: (LR|q) = eps): exceptions {p2}")
say(f"P3 r = 2 gears: pairs {p3_pairs}, edge iff (R|q) = 1 and (L|q) = eps: mismatches {p3_mis}")
say(f"    r = 1 gears: pairs {r1_pairs}, edge iff (LR|q) = eps: mismatches {r1_mis}")
tc = sum(cand.values())
tf = sum(fail2.values())
say(f"P6 the 10 bases: candidates {tc}, failing at the neighbors (r even, (R|q) = -1) {tf}, share {tf / tc:.3f}")
say(f"    among r-even candidates, share with (R|q) = +1: {sum(reven_Rplus.values()) / sum(reven_cand.values()):.3f}")
for n in without:
    say(f"    n={n}: candidates {cand[n]}, r even {reven_cand[n]}, (R|q) = -1 there {fail2[n]}")

say("P4/P5 twin pairs c * 3^b -+ 1, b = 2..500")
for c, lab in ((2, "P4 r = 1"), (4, "P5 r = 2")):
    found = [(c * 3 ** b - 1, c * 3 ** b + 1) if b < 8 else ("b", b) for b in range(2, 501)
             if isprime(c * 3 ** b - 1) and isprime(c * 3 ** b + 1)]
    say(f"  {lab}: {found}")

say("P7 twin pairs with both members <= 3000 and a >= 1: basin sizes")
p7 = 0
rows = []
for n2 in range(1, 501):
    qm, qp = 6 * n2 - 1, 6 * n2 + 1
    if not (isprime(qm) and isprime(qp)):
        continue
    a = v3(n2)
    if a == 0:
        continue
    sizes = []
    for q in (qm, qp):
        cnt = 0
        for x in range(q):
            y = x
            for _ in range(a + 2):
                if y == 2 or y == q - 2:
                    break
                y = (y * y * y - 3 * y) % q
            if y == 2 or y == q - 2:
                cnt += 1
        sizes.append(cnt)
    ok = sizes[0] == sizes[1] == 3 ** (a + 1) + 1
    p7 += not ok
    rows.append((n2, qm, qp, a, sizes))
say(f"  pairs {len(rows)}, exceptions {p7}; {rows}")

with open("session108_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
