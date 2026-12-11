"""Session 120b, P3: every KERNEL label in line_S_construction.md resolves to a theorem or def in the named file.
A label is [KERNEL `a`, `b`, File] or [KERNEL `a`, File; `c`, File2]. Names with '*' or '/' (families such as
carry_* or next_leg_L/R) are expanded: X_* matches every theorem starting with X_, A/B means A and the name with
its last letter replaced by B."""
import re

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


doc = open("line_S_construction.md", encoding="utf-8").read()
body = re.findall(r"\[KERNEL ([^\]]*)\]", doc)
table = re.findall(r"\| C\d+ \|[^|]*\| ([^|]*) \|", doc)
pairs = []
for chunk in body + table:
    for part in chunk.split(";"):
        names = re.findall(r"`([^`]+)`", part)
        files = re.findall(r"(LineSK\d+\w+)", part)
        if not files:
            continue
        f = files[-1]
        for nm in names:
            pairs.append((nm, f))
missing = []
cache = {}
for nm, f in pairs:
    if f not in cache:
        cache[f] = open(f"C:/dev/primes/proofs/{f}.lean", encoding="utf-8").read()
    src = cache[f]
    cands = [nm]
    if nm.endswith("*"):
        ok = re.search(r"^(theorem|def) " + re.escape(nm[:-1]), src, re.M) is not None
    else:
        if "/" in nm:
            base, alt = nm.split("/")
            cands = [base, base[:-1] + alt]
        ok = all(re.search(r"^(theorem|def|noncomputable def) " + re.escape(c) + r"(?![\w'])", src, re.M) for c in cands)
    if not ok:
        missing.append((nm, f))
say(f"KERNEL labels: {len(pairs)} (name, file) pairs, {len(set(pairs))} distinct; missing: {missing}")
with open("session120b_out.txt", "w") as fo:
    fo.write("\n".join(out) + "\n")
