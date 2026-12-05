"""Session 7 tests on R.8.1: anatomy of the empty runs (R.8.1.1) and the small-row frame of rows
2, 3, 5, 7 (R.8.1.2)."""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(10 ** 7)
P = [int(x) for x in np.nonzero(sieve(31000))[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def s(h):
    return (h * h - 1) // 6


def strikes_x(k, x):
    return x % k in (0, 1, 2)


def strikes_direct(k, p):
    return (p * (6 * p - 1) * (6 * p + 1)) % k == 0


def open235(p):
    return p % 2 == 1 and p % 3 != 0 and not strikes_direct(5, p)


def open_frame(p):
    return open235(p) and not strikes_direct(7, p)


def members(k, p):
    x = 6 * p + 1
    out = []
    for name, v in (("x-2=6p-1", x - 2), ("x-1=6p", x - 1), ("x=6p+1", x)):
        if v % k == 0:
            out.append(name)
    return out


def factor(n):
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


if which == "anatomy":
    bad = 0
    tot_small = tot = 0
    nonlone = []
    for run in ([17, 19], [29, 31, 37], [227, 229]):
        after = NXT[run[-1]]
        print(f"=== run {run}, stretch after: {after}")
        for h in run + [after]:
            h2 = NXT[h]
            rows = [k for k in P if 7 <= k <= h]
            lines = []
            surv = []
            fs = Counter()
            for p in range(s(h), s(h2)):
                if not open235(p):
                    continue
                x = 6 * p + 1
                i = p - s(h)
                st = [k for k in rows if strikes_x(k, x)]
                bad += st != [k for k in rows if strikes_direct(k, p)]
                bad += st != [k for k in rows if (h * h + 6 * i) % k in (0, 1, 2)]
                if not st:
                    surv.append(p)
                    lines.append(f"    p={p} i={i} x={x} OPEN; x mod 7,11,13 = {x % 7},{x % 11},{x % 13};"
                                 f" i mod 7 = {i % 7}, i mod 11 = {i % 11}, i mod 13 = {i % 13}")
                    continue
                k = st[0]
                fs[k] += 1
                mem = members(k, p)
                v = {"x-2=6p-1": x - 2, "x-1=6p": p, "x=6p+1": x}[mem[0]]
                m = v // k
                lines.append(f"    p={p} i={i} x={x} first {k} on {mem}, cofactor {m} = {factor(m) if m > 1 else [1]};"
                             f" all strikers {st}")
                if h in run:
                    tot += 1
                    tot_small += k <= 13
                    if k > 13 and len(st) > 1:
                        nonlone.append((h, p, st))
            E = len(surv)
            print(f"  stretch {h} (p {s(h)}..{s(h2) - 1}, L {s(h2) - s(h)}, h^2 mod 7,11,13 = "
                  f"{h * h % 7},{h * h % 11},{h * h % 13}): open under 2,3,5: {len(lines)}, survivors {E};"
                  f" first strikers {dict(sorted(fs.items()))}")
            for ln in lines:
                print(ln)
    print("rule mismatches:", bad)
    print(f"empty-run positions closed first by 7, 11, 13: {tot_small}/{tot} = {tot_small / tot:.3f}")
    print("large first closers that are not lone:", nonlone)

elif which == "frame":
    opens = [p for p in range(210) if open_frame(p)]
    rule = [p for p in range(210) if p % 30 in (7, 13, 17, 23) and p % 7 in (2, 3, 4, 5)]
    print("open classes mod 210:", opens, "count", len(opens), "rule matches:", opens == rule)
    gaps = [((opens[(j + 1) % 16] - opens[j]) % 210) - 1 for j in range(16)]
    print("struck runs after each open class (gap word):", gaps, "sum + 16 =", sum(gaps) + 16)
    print("palindrome (mirror):", gaps[:-1] == gaps[:-1][::-1], "; longest", max(gaps))
    # owner's C8: rows 5 and 7 alone
    r57 = [strikes_direct(5, p) or strikes_direct(7, p) for p in range(35)]
    best = cur = 0
    for b in r57 + r57:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    print("rows 5, 7 alone: longest struck run", best)
    # which rows strike each struck run's members (structure of the gap word)
    for j, g in enumerate(gaps):
        a = opens[j]
        seg = [(a + t) % 210 for t in range(1, g + 1)]
        who = ["".join(str(k) for k in (2, 3, 5, 7) if strikes_direct(k, q))[:4] for q in seg]
        print(f"  after {a:3d}: gap {g:2d}: " + " ".join(f"{q}:{w}" for q, w in zip(seg, who)))
    # F2: frame word of each stretch from h^2 mod 1260
    word = [open_frame(p) for p in range(210)]
    classes = {}
    bad = bad210 = 0
    for h in P:
        if h < 11 or h > 30000:
            continue
        a, b = s(h), s(NXT[h])
        c = (h * h) % 1260
        r = a % 210
        if c in classes:
            bad += classes[c] != r
        classes[c] = r
        fw = [open_frame(p) for p in range(a, b)]
        pred = [word[(r + t) % 210] for t in range(b - a)]
        bad += fw != pred
    print("F2: classes of h^2 mod 1260 met:", len(classes), sorted(classes.items()), "; mismatches", bad)
    by210 = {}
    for c, r in classes.items():
        by210.setdefault(c % 210, set()).add(r)
    print("start s_h mod 210 per class of h^2 mod 210:", {k: sorted(v) for k, v in sorted(by210.items())})
    print("instance: s_11 =", s(11), "s_59 =", s(59), "h^2 mod 210:", 121 % 210, 59 * 59 % 210)
    # the first frame position of each start class and the gaps that fall inside a stretch
    print("per start class r = s_h mod 210: offset of first frame-open position and the frame-open"
          " offsets in the first 60 positions")
    for c, r in sorted(classes.items(), key=lambda t: t[1]):
        offs = [t for t in range(60) if word[(r + t) % 210]]
        print(f"  h^2 = {c:4d} mod 1260 (mod 9 {c % 9}, mod 5 {c % 5}, mod 7 {c % 7}): r = {r:3d}; open offsets <60: {offs}")

elif which == "four":
    rows4 = [17, 19, 23, 29]
    a, b = s(17), s(NXT[29])
    print("run of four", rows4, "positions", a, "..", b - 1, "length", b - a)
    fo = []
    for h in rows4:
        for p in range(s(h), s(NXT[h])):
            if open_frame(p):
                x = 6 * p + 1
                st = [k for k in P if 11 <= k <= h and strikes_x(k, x)]
                fo.append((h, p, x, st))
    for h, p, x, st in fo:
        print(f"  stretch {h}: p={p} x={x} strikers among 11..{h}: {st}"
              + ("   <- open gear column" if not st else "")
              + f"   x mod 11,13,17,19,23,29 = {[x % k for k in (11, 13, 17, 19, 23, 29)]}")
    print("frame-open positions:", len(fo), "; with no striker:", [p for h, p, x, st in fo if not st])
    # frame gaps inside the run
    opens = [p for p in range(a, b) if open_frame(p)]
    gaps = [opens[j + 1] - opens[j] - 1 for j in range(len(opens) - 1)]
    print("frame gaps between frame-open positions inside the run:", gaps, "; before first",
          opens[0] - a, "after last", b - 1 - opens[-1])
    # capacity per row: strikes on frame-open positions of the run
    cap = Counter()
    for h, p, x, st in fo:
        for k in st:
            cap[k] += 1
    print("strikes on frame-open positions per row:", dict(sorted(cap.items())))
    # every run of four consecutive stretches to row 30,000: frame-open count and survivors
    E = {}
    with open("C:/dev/clean/work/R1/s6_census.txt") as f:
        for line in f:
            hh, e = map(int, line.split())
            E[hh] = e
    hs = [h for h in P if 17 <= h <= 30000]
    worst = []
    for j in range(len(hs) - 3):
        r4 = hs[j:j + 4]
        lo, hi = s(r4[0]), s(NXT[r4[-1]])
        nfo = sum(1 for p in range(lo, hi) if open_frame(p)) if r4[0] < 2000 else None
        worst.append((sum(E[h] for h in r4), r4, nfo))
    worst.sort()
    print("runs of four with the fewest open gear columns (total, rows, frame-open count):", worst[:8])

if which == "lone":
    E = {}
    with open("C:/dev/clean/work/R1/s6_census.txt") as f:
        for line in f:
            hh, e = map(int, line.split())
            E[hh] = e
    empty = [h for h in E if E[h] == 0 and h >= 7]
    rowsall = [k for k in P if k >= 11]
    nolone = []
    owners = Counter()
    tot_fo = tot_lone = 0
    for h in empty:
        rows = [k for k in rowsall if k <= h]
        fo = lone = 0
        lone_rows = Counter()
        newstrike = 0
        for p in range(s(h), s(NXT[h])):
            if not open_frame(p):
                continue
            fo += 1
            x = 6 * p + 1
            st = [k for k in rows if x % k in (0, 1, 2)]
            assert st, (h, p)
            if len(st) == 1:
                lone += 1
                lone_rows[st[0]] += 1
                if st[0] == h:
                    newstrike += 1
        tot_fo += fo
        tot_lone += lone
        if lone == 0:
            nolone.append(h)
        print(f"  empty {h:5d}: L {s(NXT[h]) - s(h):5d}, frame-open {fo:4d}, load-bearing {lone:3d}"
              f" ({lone / fo:.2f}); by row h itself {newstrike}; rows {dict(sorted(lone_rows.items()))}")
    print("empty stretches with no load-bearing closure:", nolone)
    print(f"load-bearing share over all empty stretches: {tot_lone}/{tot_fo} = {tot_lone / tot_fo:.3f}")
    # rows h whose own new strike (C6) lies in its stretch, and which of those stretches are empty
    news = []
    for h in P:
        if h < 7 or h > 30000:
            continue
        a, b = s(h), s(NXT[h])
        hp = NXT[h]
        for m in P:
            if m <= h:
                continue
            if h * m >= hp * hp:
                break
            for v in (h * m,):
                for sgn in (1, -1):
                    if (v + sgn) % 6 == 0:
                        p = (v + sgn) // 6
                        if a <= p < b and open_frame(p) and not any(
                                (6 * p + 1) % k in (0, 1, 2) for k in P if 11 <= k < h):
                            news.append((h, p))
    nrows = sorted({h for h, p in news})
    print("rows with a new strike on a frame-open position:", len(nrows), nrows[:30])
    print("of those, empty stretches:", [h for h in nrows if E.get(h) == 0])
