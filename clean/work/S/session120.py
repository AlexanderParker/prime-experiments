"""Session 120, P2: full residue sweep of K81 twin_duality.
For every twin base n' with 3 | n' and 6n' + 1 < 3000, j = v3(n'), c = n' / 3^j, and both members q = 6n' + e:
- the group traces: y mod q with y^2 - 4 = 0, or a nonzero square (e = +1), or a non-square (e = -1) (K69 halfIn);
- Img = {V_c(y) mod q : y a group trace} (K70 inImage q e c);
- for every residue X mod q: LHS = some level 1 <= i <= j has T^i X = +-1 mod q;
  RHS = X in Img and (X^2 - 4)(X^2 - 1) != 0 mod q.
Prediction: LHS == RHS for every (q, X)."""
from sympy import isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def lucV(c, m, d):
    a, b = 2 % d, c % d
    for bit in bin(m)[2:]:
        if bit == '1':
            a, b = (a * b - c) % d, (b * b - 2) % d
        else:
            a, b = (a * a - 2) % d, (a * b - c) % d
    return a


def v3(m):
    c = 0
    while m % 3 == 0:
        m //= 3
        c += 1
    return c


rows = []
exc = total = 0
for n2 in range(3, 500, 3):
    if not (isprime(6 * n2 - 1) and isprime(6 * n2 + 1)) or 6 * n2 + 1 >= 3000:
        continue
    j = v3(n2)
    c = n2 // 3 ** j
    for e in (1, -1):
        q = 6 * n2 + e
        sq = {(y * y) % q for y in range(1, q)}
        img = set()
        for y in range(q):
            t = (y * y - 4) % q
            if t == 0 or (e == 1 and t in sq) or (e == -1 and t not in sq):
                img.add(lucV(y, c, q))
        lhs_count = 0
        ex = 0
        for X in range(q):
            x, lhs = X, False
            for i in range(1, j + 1):
                x = (x * x * x - 3 * x) % q
                if x == 1 or x == q - 1:
                    lhs = True
                    break
            rhs = X in img and ((X * X - 4) * (X * X - 1)) % q != 0
            lhs_count += lhs
            ex += lhs != rhs
        total += q
        exc += ex
        rows.append((n2, j, c, q, len(img), lhs_count, ex))
say("n', j = v3(n'), c, member q, |Img|, residues X with a row at levels 1..j, exceptions")
for r in rows:
    say(f"  n' = {r[0]}, j = {r[1]}, c = {r[2]}, q = {r[3]}: |Img| = {r[4]}, row residues {r[5]}, "
        f"exceptions {r[6]}")
say(f"members {len(rows)}, residues checked {total}, exceptions {exc}")
with open("session120_out.txt", "w") as f:
    f.write("\n".join(out) + "\n")
