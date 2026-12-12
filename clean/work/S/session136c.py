"""Session 136: the floor stops of the 23 floor-walk trees, from session136b_out.txt.

For each floor stop: level k, base n, column x, its members, the composite member(s) factored completely, the
number of gears with multiplicity, the largest gear against F_k, whether the column is in the tower of level k
(3^k | x, the prime member then = +-1 mod N_k), and the class of the composite member mod N_k.
"""
import re

from sympy import factorint, isprime

rows = []
k = n = None
for line in open("session136b_out.txt", encoding="utf-8"):
    m = re.match(r"## k=(\d+) n=(\d+)", line)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        continue
    if "FLOOR STOP" in line and "(seen above)" not in line:
        x = int(line.split()[0])
        rows.append((k, n, x))

print("| k | n | column x | tower | prime member | composite member factored | gears | largest gear / F_k | class mod N_k |")
print("|---|---|---|---|---|---|---|---|---|")
gears_all = []
tower_count = 0
for (k, n, x) in rows:
    F = 6 * 3 ** k - 1
    N = F + 1
    a, b = 1 - 6 * x, 1 + 6 * x
    prime_m = [v for v in (a, b) if isprime(abs(v))]
    comp = [v for v in (a, b) if not isprime(abs(v))]
    parts = []
    for v in comp:
        f = factorint(abs(v))
        g = sum(f.values())
        gears_all.append(g)
        big = max(f)
        parts.append((v, " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(f.items())), g, big))
    tow = "yes" if x % 3 ** k == 0 else "no"
    if tow == "yes":
        tower_count += 1
    for (v, s, g, big) in parts:
        print(f"| {k} | {n} | {x} | {tow} | {prime_m[0] if prime_m else '-'} | {v} = {s} | {g} | {big} / {F} | {v % N} |")
print()
print("floor stops:", len(rows), "; in the tower:", tower_count)
print("gears with multiplicity in the composite members: min", min(gears_all), "max", max(gears_all))
print("composite members per floor stop: all floor stops have exactly one prime member:",
      all(any(isprime(abs(v)) for v in (1 - 6 * x, 1 + 6 * x)) for (_, _, x) in rows))
