"""Session 106, B5: the teeth of a twin gear q in its own coordinate. For each twin member q <= 20000 with
v = v_3(q -+ 1) >= 2, count the residues x mod q with T^k(x) = +-1 (mod q) for some 1 <= k <= v - 1 (first such k).
Prediction: 3^v - 3 in all, 2 * 3^k at level k."""
from sympy import isprime, primerange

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


tested = exc = 0
examples = []
for p in primerange(5, 20001):
    if not (isprime(p + 2) or isprime(p - 2)):
        continue
    v = max(v3(p - 1), v3(p + 1))
    if v < 2:
        continue
    per = {}
    for x in range(p):
        y = x
        for k in range(1, v):
            y = (y * y * y - 3 * y) % p
            if y == 1 or y == p - 1:
                per[k] = per.get(k, 0) + 1
                break
    total = sum(per.values())
    ok = total == 3 ** v - 3 and all(per.get(k, 0) == 2 * 3 ** k for k in range(1, v))
    tested += 1
    exc += not ok
    if not ok or len(examples) < 6:
        examples.append((p, v, total, dict(sorted(per.items()))))
say(f"B5: twin members q <= 20000 with v >= 2: {tested}; exceptions to 3^v - 3 (2 * 3^k at level k): {exc}")
say(f"B5: examples (q, v, teeth, teeth by level): {examples[:12]}")
with open("session106b_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
