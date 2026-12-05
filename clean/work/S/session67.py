"""Session 67, Part 2: the walk steps of twins on the machines 5..q, q = 5 to 29, inside the window
(q, (q + 1)^2).  Cells (leg, n): left 6n - 1, right 6n + 1.  Rows: primes 5 <= p <= q.
Output: s67_walk.json and a printed summary keyed to the pre-registration of session67.md."""
import json
from collections import Counter

QS = [5, 7, 11, 13, 17, 19, 23, 29]


def isprime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def machine(q):
    rows = [p for p in range(5, q + 1) if isprime(p)]
    h = {p: pow(3, -1, p) for p in rows}
    L = {p: pow(6, -1, p) for p in rows}           # left strike residue: p | 6n - 1
    R = {p: (-pow(6, -1, p)) % p for p in rows}    # right strike residue: p | 6n + 1
    for p in rows:
        assert R[p] == (L[p] - h[p]) % p           # left = right + h  (shift_law)
    top = (q + 1) ** 2
    nmax = (top + 1) // 6 + 1

    def val(e, n):
        return 6 * n + e

    def inwin(e, n):
        return q < val(e, n) < top

    def blk(e, n):
        return [p for p in rows if val(e, n) % p == 0]

    def stop(e, n):
        return inwin(e, n) and not blk(e, n)

    for n in range(1, nmax + 1):
        for e in (-1, 1):
            if inwin(e, n):
                assert stop(e, n) == isprime(val(e, n)), (q, e, n)
    cols = [n for n in range(1, nmax + 1) if inwin(-1, n) or inwin(1, n)]
    full = [n for n in cols if inwin(-1, n) and inwin(1, n)]
    twins = [n for n in full if stop(-1, n) and stop(1, n)]
    tw = set(twins)
    return dict(q=q, rows=rows, h=h, L=L, R=R, top=top, val=val, inwin=inwin, blk=blk, stop=stop,
                cols=cols, full=full, twins=twins, tw=tw)


def status(M, e, n):
    if not M["inwin"](e, n):
        return "out"
    if n in M["tw"]:
        return "twin"
    return "stop" if M["stop"](e, n) else "blocked"


out = {}
pool = Counter()
for q in QS:
    M = machine(q)
    rows, h, L, R, twins, tw = M["rows"], M["h"], M["L"], M["R"], M["twins"], M["tw"]
    inwin, blk, stop = M["inwin"], M["blk"], M["stop"]
    res = dict(q=q, twins=twins, ntw=len(twins), rows=rows, h=h)
    # T1: twin iff every row has d_L not in {0, p - h}
    t1x = 0
    for n in M["full"]:
        law = all(((n - L[p]) % p) not in (0, (p - h[p]) % p) for p in rows)
        if law != (n in tw):
            t1x += 1
    res["T1_exceptions"] = t1x
    res["T1_columns"] = len(M["full"])
    # gaps
    gaps = []
    for a, b in zip(twins, twins[1:]):
        word = ""
        for n in range(a + 1, b):
            sl, sr = stop(-1, n), stop(1, n)
            assert not (sl and sr)
            word += "L" if sl else ("R" if sr else "0")
        gaps.append(dict(a=a, b=b, word=word, nL=word.count("L"), nR=word.count("R")))
    res["gaps"] = gaps
    # B1, B2, B3 over blocked cells in gaps
    b1x = 0
    b1tw = 0
    b1stat = Counter()
    b2x = 0
    b2stat = Counter()
    b3 = Counter()
    for g in gaps:
        for n in range(g["a"] + 1, g["b"]):
            for e in (-1, 1):
                if not inwin(e, n) or stop(e, n):
                    continue
                bs = blk(e, n)
                b3[len(bs)] += 1
                for p in bs:
                    if e == 1:   # right cell blocked: true shift to left n + h; brief's column n - h
                        ts, te = n + h[p], -1
                        bc, be = n - h[p], -1
                    else:        # left cell blocked: true shift to right n - h; brief's column n + h
                        ts, te = n - h[p], 1
                        bc, be = n + h[p], 1
                    if (6 * ts + te) % p != 0:
                        b1x += 1
                    if ts in tw:
                        b1tw += 1
                    b1stat[status(M, te, ts)] += 1
                    if (6 * bc + be) % p == 0:
                        b2x += 1
                    b2stat[(be, status(M, be, bc))] += 1
    # window baselines for B2
    base = {}
    for e in (-1, 1):
        cells = [n for n in M["cols"] if inwin(e, n)]
        base[e] = dict(open=sum(stop(e, n) for n in cells) / len(cells),
                       twin=sum(n in tw for n in cells) / len(cells))
    res["B1"] = dict(exceptions=b1x, at_twin=b1tw, status=dict(b1stat))
    res["B2"] = dict(exceptions=b2x, status={f"{k[0]}:{k[1]}": v for k, v in b2stat.items()},
                     base={str(k): v for k, v in base.items()})
    res["B3"] = dict(b3)
    # A1, A2, A3
    a1x = 0
    cls = Counter()
    a2 = []
    a2x = 0
    a3 = Counter()
    a3cells = 0
    nb = []
    for t in twins:
        c = t % 5
        cls[c] += 1
        ok = {0: (6 * (t - 1) + 1) % 5 == 0 and (6 * (t + 1) - 1) % 5 == 0,
              2: (6 * (t - 1) - 1) % 5 == 0,
              3: (6 * (t + 1) + 1) % 5 == 0}.get(c, False)
        if not ok:
            a1x += 1
        rec = dict(t=t, cls=c)
        for side, m in (("before", t - 1), ("after", t + 1)):
            cell = {}
            for e, nm in ((-1, "L"), (1, "R")):
                cell[nm] = dict(status=status(M, e, m), rows=blk(e, m))
                if inwin(e, m) and not stop(e, m):
                    a3cells += 1
                    for p in blk(e, m):
                        a3[p] += 1
            rec[side] = cell
            if stop(-1, m) and stop(1, m):
                a2.append((t, side, c))
                if not ((side == "before" and c == 3) or (side == "after" and c == 2)):
                    a2x += 1
        # rows' columns since last strike at the twin
        rec["dL"] = {p: (t - L[p]) % p for p in rows}
        rec["dR"] = {p: (t - R[p]) % p for p in rows}
        nb.append(rec)
    res["A1"] = dict(exceptions=a1x, classes=dict(cls))
    res["A2"] = dict(columns=a2, exceptions=a2x)
    res["A3"] = dict(cells=a3cells, rows=dict(a3))
    res["twin_records"] = nb
    # F1: first twin, walk on each leg from the window's start
    t0 = twins[0]
    walks = {}
    for e, nm in ((-1, "L"), (1, "R")):
        start = min(n for n in M["cols"] if inwin(e, n))
        walks[nm] = [dict(n=n, N=6 * n + e, stop=stop(e, n), rows=blk(e, n))
                     for n in range(start, t0 + 1)]
    wstart = min(M["cols"])
    res["F1"] = dict(window_first_col=wstart, first_twin=t0, offset=t0 - wstart, walks=walks)
    out[q] = res

json.dump(out, open("C:/dev/clean/work/S/s67_walk.json", "w"), indent=1, default=str)

# summary
print("q ntw T1x/cols | gaps eq<=3 share | W2 both-legs | W3 alt(>=2 stops) | B1x attw | B2x | B3 one-row")
tot = Counter()
for q in QS:
    r = out[q]
    gs = r["gaps"]
    eq = sum(g["nL"] == g["nR"] for g in gs)
    le3 = sum(abs(g["nL"] - g["nR"]) <= 3 for g in gs)
    both = sum(g["nL"] > 0 and g["nR"] > 0 for g in gs)
    alt_n = 0
    alt_ok = 0
    for g in gs:
        s = [c for c in g["word"] if c != "0"]
        if len(s) >= 2:
            alt_n += 1
            alt_ok += all(s[i] != s[i + 1] for i in range(len(s) - 1))
    b3 = r["B3"]
    one = b3.get(1, 0) / max(1, sum(b3.values()))
    print(q, r["ntw"], f'{r["T1_exceptions"]}/{r["T1_columns"]}', "|", len(gs), eq, le3, "|", both, "|",
          alt_ok, "/", alt_n, "|", r["B1"]["exceptions"], r["B1"]["at_twin"], "|", r["B2"]["exceptions"],
          "|", round(one, 3), dict(b3))
    for k, v in (("gaps", len(gs)), ("eq", eq), ("le3", le3), ("both", both), ("altn", alt_n),
                 ("alt", alt_ok)):
        tot[k] += v
print("pooled", dict(tot), "eq share", round(tot["eq"] / tot["gaps"], 3), "le3", round(tot["le3"] / tot["gaps"], 3),
      "alt share", round(tot["alt"] / max(1, tot["altn"]), 3))
print()
print("B1 status of shifted strike, B2 status of brief's column vs window base")
for q in QS:
    r = out[q]
    print(q, r["B1"]["status"], "|", r["B2"]["status"], "| base", {k: {a: round(b, 3) for a, b in v.items()} for k, v in r["B2"]["base"].items()})
print()
print("A1 exceptions, classes; A2 quadruplet columns; A3 rows of blocked neighbour cells")
for q in QS:
    r = out[q]
    print(q, r["A1"], "|", r["A2"], "|", r["A3"])
print()
for q in QS:
    r = out[q]
    f = r["F1"]
    print("F1", q, "window col", f["window_first_col"], "first twin col", f["first_twin"], "offset", f["offset"])
    for nm in ("L", "R"):
        print("   ", nm, [(w["n"], w["N"], "stop" if w["stop"] else w["rows"]) for w in f["walks"][nm]])
print()
for q in QS:
    print(q, "words:", " ".join(g["word"] or "-" for g in out[q]["gaps"]))
