"""Session 144, part 2b: the full output of session144a.py (6.8 MB) cut to the 1 MB limit, and the composite steps of
the three first paths read in their own coordinate.

1. Input: the full output of session144a.py (kept outside work/S). Output: session144a_out.txt (every line, except
   that each full list of twin columns is replaced by its count per level) and session144a_deep.txt (every twin
   column of level >= 2 found, per base: column, level, own-window mark; the members are 6c - 1 and 6c + 1).
2. The composite steps. From a column x, a member M = 1 -+ 6x splits as M = a* b* (a*, b* = 1 mod 6, signed); the
   step to the column of b* lands on the pair (b*, 2 - b*). Identity (K82 `slot_shift`, the two factors swapped):
   a* (2 - b*) = 2 a* - M. With M = 1 - 6x: a* (2 - b*) = (2 a* - 1) + 6x; with M = 1 + 6x: a* (2 - b*) =
   (2 a* - 1) - 6x. So a prime p not dividing a* divides 2 - b* iff p | (2 a* - 1) +- 6x. Printed per step: a*, b*,
   2 - b*, the deep prime p of the next step, p | 6x, p | 2a* - 1.
"""
import re
import sys
from collections import Counter

from sympy import factorint, isprime

FULL = sys.argv[1]
OUT = "C:/dev/clean/work/S/session144a_out.txt"
DEEP = "C:/dev/clean/work/S/session144a_deep.txt"
OUTB = "C:/dev/clean/work/S/session144b_out.txt"


def v3(c):
    v = 0
    while c % 3 == 0:
        c //= 3
        v += 1
    return v


def star(a):
    return a if a % 6 == 1 else -a


def fstr(m):
    m = abs(m)
    if m == 1:
        return "1"
    return " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factorint(m).items()))


# ---------- 1. cut the output ----------
lines = open(FULL, encoding="utf-8").read().splitlines()
out, deep = [], []
cur = None
for l in lines:
    m = re.match(r"### \(n, k\) = \((\d+), (\d+)\)", l)
    if m:
        cur = (int(m.group(1)), int(m.group(2)))
        if cur[1] == 2:
            deep.append("")
            deep.append(f"## (n, k) = ({cur[0]}, 2): every twin column of level >= 2 found (column: level, W = own window)")
    if l.startswith("twin columns found (column: level): "):
        body = l[len("twin columns found (column: level): "):]
        lv = Counter(int(t.split(": ")[1]) for t in body.split(", ")) if body else Counter()
        out.append("twin columns found, count per level (the full list is cut to keep the file under 1 MB): "
                   + ", ".join(f"level {v}: {lv[v]}" for v in sorted(lv)))
        continue
    m = re.match(r"- deep end: column (\d+), level (\d+), members \((\d+), (\d+)\), own window: (\w+)", l)
    if m:
        deep.append(f"{m.group(1)}: {m.group(2)}{' W' if m.group(5) == 'yes' else ''}")
        continue
    out.append(l)
out.insert(1, "")
out.insert(2, "This file is the output of session144a.py with two cuts made by session144b.py: each full list of twin "
              "columns is replaced by its count per level, and every twin column of level >= 2 is listed in "
              "session144a_deep.txt.")
open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
# join the deep list per base into wrapped lines
dl = ["# Session 144: every twin column of level >= k found in R_2(n), the 12 gate bases (from session144a.py)",
      "", "Format: column: level, W when both members 6c -+ 1 lie below F_v^2 (v the level, F_v = 2 * 3^(v+1) - 1)."]
buf = []
for t in deep:
    if t == "" or t.startswith("## "):
        if buf:
            dl.append(", ".join(buf))
            buf = []
        dl.append(t)
    else:
        buf.append(t)
if buf:
    dl.append(", ".join(buf))
open(DEEP, "w", encoding="utf-8").write("\n".join(dl) + "\n")

# ---------- 2. the composite steps ----------
pr_lines = []


def pr(s):
    pr_lines.append(s)


pr("# Session 144, the composite steps of the first deep paths (session144b.py)")
pr("")
pr("Identity (K82 slot_shift with the two factors swapped): for a member M of column x split as M = a* b*,")
pr("a* (2 - b*) = 2 a* - M, i.e. (2 a* - 1) + 6x when M = 1 - 6x and (2 a* - 1) - 6x when M = 1 + 6x.")
pr("")
paths = {}
cur = None
for l in lines:
    m = re.match(r"### \(n, k\) = \((\d+), 2\)", l)
    if m:
        cur = int(m.group(1))
        continue
    m = re.match(r"  from column (\d+):", l)
    if m and cur is not None:
        paths.setdefault(cur, []).append([int(m.group(1)), None])
        continue
    m = re.match(r"    divisor (\d+)", l)
    if m and cur is not None:
        paths[cur][-1][1] = int(m.group(1))
for n in (856, 1078, 2353):
    st = paths[n]
    pr(f"## n = {n}: {len(st)} steps")
    for i, (x, d) in enumerate(st):
        for M in (1 - 6 * x, 1 + 6 * x):
            if M % d == 0:
                break
        bs = star(d)
        a = M // bs
        assert a % 6 == 1 and a * bs == M
        slot = 2 - bs
        assert a * slot == 2 * a - M
        nxt = st[i + 1][1] if i + 1 < len(st) else None
        pr(f"step {i + 1}: from column {x} (level {v3(x)}), member M = {M} ({'1 - 6x' if M == 1 - 6 * x else '1 + 6x'})")
        pr(f"  b* = {bs} = {fstr(bs)}; a* = M / b* = {a} = {fstr(a)}")
        pr(f"  2 - b* = {slot} = {fstr(slot)}; 2 a* - 1 = {2 * a - 1} = {fstr(2 * a - 1)}")
        if i + 1 < len(st):
            p = nxt
        else:
            p = None
        # the deep twin prime carried by 2 - b*: the divisor of the next step if it is prime, else every prime of it
        targets = [p] if (p is not None and isprime(p)) else ([q for q, _ in factorint(p).items()] if p else [])
        if p is None:
            pr("  (last step: b* itself is the twin member)")
        else:
            pr(f"  next divisor {p}{'' if isprime(p) else ' = ' + fstr(p)} divides 2 - b*: {slot % p == 0}")
            for q in targets:
                pr(f"  prime {q}: divides 6x: {(6 * x) % q == 0}; divides 2a* - 1: {(2 * a - 1) % q == 0}")
    pr("")
open(OUTB, "w", encoding="utf-8").write("\n".join(pr_lines) + "\n")
print("done", len(out), len(dl))
