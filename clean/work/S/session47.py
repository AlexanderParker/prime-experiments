"""Session 47, line S: the longest struck run of the two-tooth machine against the window.

T1: full-period scan q = 5..29 (run, record starts, histogram of gaps between openings).
T2: anatomy of the record runs at q = 13..29 (strikers, one-striker columns, the kills of the newest row).
T3: law JL: the histogram of the new machine predicted from the old machine's gaps, against the direct scan.
Column c is struck by row p iff p | 6c - 1 or p | 6c + 1, i.e. c = +-6^(-1) mod p.
"""
import math

import numpy as np

ROWS = [5, 7, 11, 13, 17, 19, 23, 29]
NEXT = {5: 7, 7: 11, 11: 13, 13: 17, 17: 19, 19: 23, 23: 29, 29: 31}
OUT = "C:/dev/clean/work/S/s47_anatomy.txt"


def u(p):
    return pow(6, -1, p)


def rows_to(q):
    return [p for p in ROWS if p <= q]


def period(q):
    return math.prod(rows_to(q))


def openings(q):
    """All openings of the machine 5..q over one period (q <= 23)."""
    P = period(q)
    struck = np.zeros(P, dtype=bool)
    for p in rows_to(q):
        struck[u(p)::p] = True
        struck[p - u(p)::p] = True
    return P, np.flatnonzero(~struck).astype(np.int64)


def scan_chunked(q, chunk=1 << 25):
    """Histogram of gaps and record starts by a chunked scan of the full period."""
    P = period(q)
    hist = np.zeros(512, dtype=np.int64)
    prev = first = None
    best, recs = 0, []
    for a in range(0, P, chunk):
        n = min(chunk, P - a)
        struck = np.zeros(n, dtype=bool)
        for p in rows_to(q):
            for r in (u(p), p - u(p)):
                struck[(r - a) % p::p] = True
        o = np.flatnonzero(~struck).astype(np.int64) + a
        if first is None:
            first = int(o[0])
        oo = o if prev is None else np.concatenate((np.array([prev], dtype=np.int64), o))
        g = np.diff(oo)
        hist += np.bincount(g, minlength=512)
        mx = int(g.max())
        if mx > best:
            best, recs = mx, []
        if mx == best:
            recs += [int(x) + 1 for x in oo[:-1][g == best]]
        prev = int(o[-1])
    wrap = first + P - prev
    hist[wrap] += 1
    if wrap > best:
        best, recs = wrap, []
    if wrap == best:
        recs.append((prev + 1) % P)
    return P, hist, best, sorted(recs)


def window_cols(q):
    return sum(1 for c in range(1, q * q) if 6 * c - 1 > q and 6 * c + 1 <= q * q)


def strikers(c, q):
    out = []
    for p in rows_to(q):
        r = c % p
        if r == u(p):
            out.append((p, "L"))  # p | 6c - 1, lower member
        elif r == p - u(p):
            out.append((p, "U"))  # p | 6c + 1, upper member
    return out


def predict(o, P, qn):
    """Histogram of the gaps of M + qn from the gaps of M (law JL), with the record chains."""
    m = (qn + 1) // 6
    N = len(o)
    d = np.diff(o, append=o[0] + P)
    z = d % qn
    c0, cA, cB = z == 0, z == 2 * m, z == qn - 2 * m
    dprev, c0p, cAp, cBp = np.roll(d, 1), np.roll(c0, 1), np.roll(cA, 1), np.roll(cB, 1)
    size = 1024
    hist = np.bincount(d, weights=(qn - 4 + 2 * c0 + cA + cB).astype(np.float64), minlength=size).astype(np.int64)
    n_start, best, best_info, bad_inner = 0, int(d.max()), [], 0
    kill_hist = {}
    for tooth in (1, -1):
        start = ~(c0p | cAp) if tooth == 1 else ~(c0p | cBp)
        idx = np.flatnonzero(start)
        n_start += len(idx)
        tot = dprev[idx] + d[idx]
        th = np.full(len(idx), tooth, dtype=np.int8)
        kills = np.ones(len(idx), dtype=np.int16)
        pads = np.zeros(len(idx), dtype=np.int16)
        cur = idx.copy()
        active = np.ones(len(idx), dtype=bool)
        while True:
            a = np.flatnonzero(active)
            if len(a) == 0:
                break
            ci, t = cur[a], th[a]
            k0 = c0[ci]
            cont = k0 | ((t == -1) & cA[ci]) | ((t == 1) & cB[ci])
            active[a[~cont]] = False
            go = a[cont]
            th[go] = np.where(k0[cont], t[cont], -t[cont])
            pads[go] += k0[cont]
            cur[go] = (ci[cont] + 1) % N
            tot[go] += d[cur[go]]
            kills[go] += 1
        hist += np.bincount(tot, minlength=size)
        for k, cnt in zip(*np.unique(kills, return_counts=True)):
            kill_hist[int(k)] = kill_hist.get(int(k), 0) + int(cnt)
        mx = int(tot.max())
        if mx > best:
            best, best_info = mx, []
        if mx == best:
            for j in np.flatnonzero(tot == best):
                best_info.append((int(o[idx[j]]), tooth, int(kills[j]), int(pads[j])))
    assert hist.sum() == N * (qn - 2), (hist.sum(), N * (qn - 2))
    # S_t*(q): longest stretch whose interior gaps are all >= t* = ceil((qn - 1)/3)
    tstar = -((-(qn - 1)) // 3)
    nb = np.flatnonzero(d < tstar)
    pre = np.concatenate(([0], np.cumsum(d)))
    tots = pre[nb[1:] + 1] - pre[nb[:-1]]
    s_t = max(int(tots.max()) if len(tots) else 0, int(P - pre[nb[-1]] + pre[nb[0] + 1]))
    f2 = int((d + dprev).max())
    return hist, best, best_info, kill_hist, s_t, tstar, f2


def main():
    data = {}
    print("T1: full-period scan")
    print("  q | period | openings | J (longest struck run) | record runs | stretch cols | window cols | J < W")
    for q in ROWS:
        if q <= 23:
            P, o = openings(q)
            d = np.diff(o, append=o[0] + P)
            F = int(d.max())
            starts = sorted((int(x) + 1) % P for x in o[d == F])
            hist = np.bincount(d, minlength=512).astype(np.int64)
            data[q] = dict(P=P, o=o, hist=hist, F=F, starts=starts)
        else:
            P, hist, F, starts = scan_chunked(q)
            data[q] = dict(P=P, o=None, hist=hist, F=F, starts=starts)
        g2 = NEXT[q]
        L = (g2 * g2 - q * q) // 6
        W = window_cols(q)
        nopen = int(data[q]["hist"].sum())
        assert nopen == math.prod(p - 2 for p in rows_to(q))
        print(f"  {q} | {P} | {nopen} | {F - 1} | {len(starts)} | {L} | {W} | {F - 1 < W}", flush=True)
    print(f"  q = 29 record starts: {data[29]['starts']}; P - s - 41: {[data[29]['P'] - s - 41 for s in data[29]['starts']]}")
    h29 = data[29]["hist"]
    print(f"  q = 29 gaps (F convention) present above 34: {[int(g) for g in np.flatnonzero(h29) if g > 34]} "
          f"with counts {[int(h29[g]) for g in np.flatnonzero(h29) if g > 34]}")

    print("T3: JL prediction from the old machine against the direct scan")
    print("  step | m | old openings | bins differing | record from chains | chains at the record (kills, pads) | "
          "kills histogram of all chains | F_2(old) | t* | S_t*(old) | W(new)")
    chain_recs = {}
    for q in ROWS[:-1]:
        qn = NEXT[q]
        hist, best, info, kh, s_t, tstar, f2 = predict(data[q]["o"], data[q]["P"], qn)
        direct = data[qn]["hist"]
        n = max(len(hist), len(direct))
        a = np.zeros(n, dtype=np.int64)
        b = np.zeros(n, dtype=np.int64)
        a[:len(hist)] = hist
        b[:len(direct)] = direct
        diff = int((a != b).sum())
        chain_recs[qn] = info
        shapes = sorted(set((k, pd) for (_, _, k, pd) in info))
        print(f"  {q} -> {qn} | {(qn + 1) // 6} | {len(data[q]['o'])} | {diff} | {best} | {len(info)} {shapes} | {kh} | "
              f"{f2} | {tstar} | {s_t} | {window_cols(qn)}", flush=True)

    print("T2: anatomy of the record runs, q = 13..29 (full listing in s47_anatomy.txt)")
    lines = []
    for q in [13, 17, 19, 23, 29]:
        P, F, starts = data[q]["P"], data[q]["F"], data[q]["starts"]
        J = F - 1
        prev_q = max(p for p in ROWS if p < q)
        Jold = data[prev_q]["F"] - 1
        m = (q + 1) // 6
        rows = rows_to(q)
        five_counts, sole_fail, kill_counts, pad_fail, old_rec_inside, patterns = set(), 0, {}, 0, 0, {}
        sole_rows_count = {p: [] for p in rows}
        classes = set()
        lines.append(f"==== q = {q}: period {P}, J = {J}, {len(starts)} record runs; row {q} = 6 x {m} "
                     f"{'+' if q % 6 == 1 else '-'} 1, short arc {2 * m}, long arc {q - 2 * m}; J({prev_q}) = {Jold}")
        for s in starts:
            mirror = (P - s - J + 1) % P
            classes.add(min(s, mirror))
            cols = list(range(s, s + J))
            st = [strikers(c % P, q) for c in cols]
            assert all(st) and not strikers((s - 1) % P, q) and not strikers((s + J) % P, q)
            five_counts.add(sum(1 for x in st if any(p == 5 for p, _ in x)))
            sole = {p: [i for i, x in enumerate(st) if len(x) == 1 and x[0][0] == p] for p in rows}
            sole_fail += sum(1 for p in rows if not sole[p])
            for p in rows:
                sole_rows_count[p].append(len(sole[p]))
            kills = sole[q]
            kill_counts[len(kills)] = kill_counts.get(len(kills), 0) + 1
            teeth = ["+m" if (cols[i] % q) == m else "-m" for i in kills]
            edges = [-1] + kills + [J]
            old_runs = [edges[i + 1] - edges[i] - 1 for i in range(len(edges) - 1)]
            inner = old_runs[1:-1]
            pad_fail += sum(1 for r in inner if r not in (2 * m - 1, q - 2 * m - 1))
            old_rec_inside += any(r == Jold for r in old_runs)
            pat = " ".join(f"{old_runs[i]} [{teeth[i]}]" for i in range(len(kills))) + f" {old_runs[-1]}"
            patterns[pat] = patterns.get(pat, 0) + 1
            n1 = sum(1 for x in st if len(x) == 1)
            lines.append(f"-- run at s = {s} (mirror start {mirror}); s mod rows: "
                         f"{', '.join(f'{s % p} mod {p}' for p in rows)}; one-striker columns {n1} of {J}; "
                         f"kills of row {q} at offsets {kills} ({', '.join(teeth)}); old runs {old_runs}")
            for i, x in enumerate(st):
                tag = " <- only striker" if len(x) == 1 else ""
                lines.append(f"   +{i:2d}  c = {cols[i]}  ({6 * cols[i] - 1}, {6 * cols[i] + 1})  "
                             f"{' '.join(f'{p}{w}' for p, w in x)}{tag}")
        print(f"  q = {q}: J = {J}, record runs {len(starts)} in {len(classes)} mirror classes; row 5 strikes "
              f"{sorted(five_counts)} columns (L - floor(3L/5) = {J - (3 * J) // 5}); rows with no sole column: "
              f"{sole_fail}; kills of row {q} per run {kill_counts}; inner old runs off {{2m - 1, q - 2m - 1}} = "
              f"{{{2 * m - 1}, {q - 2 * m - 1}}}: {pad_fail}; runs holding an old record run ({Jold}): "
              f"{old_rec_inside}")
        for pat, cnt in sorted(patterns.items(), key=lambda kv: -kv[1]):
            print(f"      old runs and kills: {pat}   x {cnt}")
        print(f"      sole-striker columns per row (min..max over the runs): "
              f"{', '.join(f'{p}: {min(v)}..{max(v)}' for p, v in sole_rows_count.items())}")
        print(f"      starts: {starts if len(starts) <= 20 else starts[:20]}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  written {OUT}: {len(lines)} lines")


main()
