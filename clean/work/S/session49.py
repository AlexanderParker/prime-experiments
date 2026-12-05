"""Session 49, line S: the corrected step statement EL'(q), taken apart by the number of hits.

Column c is struck by row p iff p | 6c - 1 or p | 6c + 1, i.e. c = +-6^(-1) mod p. An opening is a column no row
strikes. F = largest gap between consecutive openings; F_2, F_3 = largest sum of two, three consecutive gaps.
A stretch with t hits = t + 1 consecutive gaps g_0, h_1, .., h_(t-1), g_t; it lies on a comb {x, x + a} + nZ iff the
residues of the inner gaps h_i mod n, zeros dropped, alternate a, -a, a, ..

Parts (first argument):  F   check of the owner's run F (78 columns; laps 30 and 31 at the machine 5..29)
                         SL  the slice table (largest stretch per number of hits, every admissible lap)
                         X   the one-row exchange at one hit (test X)
Second argument: a folder for the cached gap sequence of the machine 5..29 (215 MB, not kept in the repository).
"""
import math
import os
import sys
import time

import numpy as np

PR = [5, 7, 11, 13, 17, 19, 23, 29]
FQ = {5: 2, 7: 5, 11: 7, 13: 11, 17: 18, 19: 25, 23: 34, 29: 43}
F2Q = {5: 4, 7: 7, 11: 11, 13: 16, 17: 25, 19: 31, 23: 39, 29: 55}
F3Q = {5: 5, 7: 11, 11: 16, 13: 23, 17: 28, 19: 35, 23: 50, 29: 65}
T0 = time.time()


def u(p):
    return pow(6, -1, p)


def rows_of(q):
    return [p for p in PR if p <= q]


def admissible(q, hi):
    P = math.prod(rows_of(q))
    return [n for n in range(q + 1, hi + 1) if math.gcd(n, P) == 1]


def n_min(q):
    return admissible(q, 2 * q + 2)[0]


def gaps_chunked(rows, chunk=1 << 27):
    """Cyclic gap sequence of one period, from the opening at column 0, as uint8."""
    P = math.prod(rows)
    out, first, last = [], None, None
    for c0 in range(0, P, chunk):
        ln = min(chunk, P - c0)
        struck = np.zeros(ln, dtype=bool)
        for p in rows:
            struck[(u(p) - c0) % p::p] = True
            struck[(-u(p) - c0) % p::p] = True
        o = np.flatnonzero(~struck)
        if len(o) == 0:
            continue
        if first is None:
            first = c0 + int(o[0])
        else:
            out.append(np.array([c0 + int(o[0]) - last], dtype=np.uint8))
        out.append(np.diff(o).astype(np.uint8))
        last = c0 + int(o[-1])
    out.append(np.array([first + P - last], dtype=np.uint8))
    return P, first, np.concatenate(out)


def gaps(q, cache_dir=None):
    rows = rows_of(q)
    if q < 29 or cache_dir is None:
        return gaps_chunked(rows)
    path = os.path.join(cache_dir, "gaps29.npy")
    if os.path.exists(path):
        return math.prod(rows), 0, np.load(path)
    P, first, d = gaps_chunked(rows)
    assert first == 0
    np.save(path, d)
    return P, first, d


def comb(d, P, n):
    """Session 48 routine, unchanged in its logic: every tooth distance at once on the cyclic gap sequence."""
    N = len(d)
    d = d.astype(np.int64)
    pre = np.concatenate(([0], np.cumsum(d)))
    e = d % n
    nz = np.flatnonzero(e)
    K = len(nz)
    h = n // 2
    G = np.zeros(h + 1, dtype=np.int64)
    HT = np.zeros(h + 1, dtype=np.int64)
    f = e[nz]

    def pos(j):
        return nz[j % K] + N * (j // K)

    def pe(x):
        return pre[x % N] + P * (x // N)

    k = np.arange(K)
    A0, B0 = pos(k), pos(k + 1)
    tot0 = pe(B0 + 1) - pe(A0)
    E0 = int(tot0.max())
    b = (f + np.roll(f, -1)) % n == 0
    br = np.flatnonzero(~b)
    if len(br) == 0:
        return E0, None, None
    start = (br + 1) % K
    end = np.roll(br, -1)
    L = (end - start) % K + 1
    A, B = pos(br), pos(br + L + 1)
    tot, hits = pe(B + 1) - pe(A), B - A
    cls = np.minimum(f[start], n - f[start])
    np.maximum.at(G, cls, tot)
    np.maximum.at(HT, cls, hits)
    return E0, G, HT


def comb_seg(d, n, seg=1 << 24, lap_over=4096, watch=None, first=0):
    """The same routine on the cyclic sequence cut into segments (memory): a chain is taken in the segment that holds
    its first gap. Returns E0, G (largest chain per tooth distance), the number of chains at each (class, total) as
    a table, and the chains with total >= watch as (class, total, hits, o_0, gaps)."""
    N = len(d)
    h = n // 2
    cap = 4096
    table = np.zeros((h + 1) * cap, dtype=np.int64)
    E0 = 0
    hot = []
    base = first
    for s in range(0, N, seg):
        C = min(seg, N - s)
        ii = np.arange(s, s + C + lap_over) % N
        dd = d[ii].astype(np.int64)
        pre = np.concatenate(([0], np.cumsum(dd)))
        e = dd % n
        nz = np.flatnonzero(e)
        f = e[nz]
        tot0 = pre[nz[1:] + 1] - pre[nz[:-1]]
        ok0 = nz[:-1] < C
        E0 = max(E0, int(tot0[ok0].max()))
        b = (f[:-1] + f[1:]) % n == 0
        br = np.flatnonzero(~b)
        assert len(br) >= 2 and nz[br[-1]] >= C, "a chain runs past the segment overlap"
        A = nz[br[:-1]]
        B = nz[br[1:] + 1]
        tot = pre[B + 1] - pre[A]
        fs = f[br[:-1] + 1]
        cls = np.minimum(fs, n - fs)
        sel = A < C
        assert int(tot[sel].max()) < cap
        table += np.bincount(cls[sel] * cap + tot[sel], minlength=(h + 1) * cap)
        if watch is not None:
            for i in np.flatnonzero(sel & (tot >= watch)):
                a_, b_ = int(A[i]), int(B[i])
                hot.append((int(cls[i]), int(tot[i]), b_ - a_, base + int(pre[a_]), [int(x) for x in dd[a_:b_ + 1]]))
        base += int(pre[C])
    table = table.reshape(h + 1, cap)
    G = np.zeros(h + 1, dtype=np.int64)
    for a in range(1, h + 1):
        w = np.flatnonzero(table[a])
        G[a] = int(w[-1]) if len(w) else 0
    return E0, G, table, hot


def strikers(c, rows):
    return [p for p in rows if (6 * c - 1) % p == 0 or (6 * c + 1) % p == 0]


# ---------------------------------------------------------------------------------------------- part F
def part_f(cache_dir):
    rows = PR
    print("F(a). The 78 columns c = 289,373,950 + j, j = 0..77, of the machine 5..29, from the definition")
    c0 = 289_373_950
    st = [strikers(c0 + j, rows) for j in range(78)]
    opens = [j for j in range(78) if not st[j]]
    print(f"  open at offsets {opens}; gaps {[b - a for a, b in zip(opens, opens[1:])]}")
    inner = opens[1:-1]
    print(f"  interior openings mod 5: {[(c0 + j) % 5 for j in inner]}; mod 30: {[(c0 + j) % 30 for j in inner]}")
    x = (c0 + inner[0]) % 30
    teeth = [j for j in range(78) if (c0 + j) % 30 in (x, (x + 7) % 30)]
    print(f"  comb positions (classes {x}, {(x + 7) % 30} mod 30) in the stretch at offsets {teeth}: "
          f"strikers {[st[j] for j in teeth]}")
    print(f"  columns struck by one row only: {sum(1 for s in st if len(s) == 1)}; "
          f"row 5 strikes {sum(1 for s in st if 5 in s)} columns, none of them a comb position: "
          f"{all(5 not in st[j] for j in teeth)}")

    print("gates of the segmented routine: machines 5..19 and 5..23 against the cyclic routine")
    bad = 0
    for q, laps in ((19, range(5, 41)), (23, (24, 25, 27, 30, 31, 35))):
        P, first, d = gaps(q)
        for n in laps:
            E0, G, HT = comb(d, P, n)
            E0s, Gs, _, _ = comb_seg(d, n, seg=1 << 18 if q == 19 else 1 << 21, lap_over=4096)
            if E0 != E0s or G is None or not np.array_equal(G, Gs):
                bad += 1
                print(f"   DIFFERENCE q = {q}, n = {n}")
    print(f"  differences: {bad}", flush=True)

    print("F(b). The machine 5..29 on its full period")
    P, first, d = gaps(29, cache_dir)
    N = len(d)
    s = d.astype(np.int16)
    s2 = s + np.roll(s, -1)
    s3 = s2 + np.roll(s, -2)
    print(f"  period {P:,}; openings {N:,}; F = {int(d.max())}, F_2 = {int(s2.max())}, F_3 = {int(s3.max())} "
          f"[{time.time() - T0:.0f} s]", flush=True)
    del s, s2, s3
    for n in (30, 31):
        E0, G, table, hot = comb_seg(d, n, watch=43 + n - 9)
        E = [max(E0, int(G[a])) for a in range(1, n // 2 + 1)]
        exc = [(a, E[a - 1]) for a in range(1, n // 2 + 1) if E[a - 1] > 43 + n]
        print(f"F(c). lap {n}: one-class E0 = {E0}; E by a = 1..{n // 2}: {E}")
        print(f"  F + n = {43 + n}; exceptions (a, E): {exc}; largest E - F - n = {max(E) - 43 - n} "
              f"at a = {[a for a in range(1, n // 2 + 1) if E[a - 1] == max(E)]}")
        top = max(t[1] for t in hot) if hot else None
        for cl, tot, hits, o0, g in sorted(hot, key=lambda t: (-t[1], t[3])):
            if tot >= top - 0 or tot > 43 + n:
                print(f"   chain: a = {cl}, total {tot}, hits {hits}, o_0 = {o0:,}, gaps {g}")
        if n == 31:
            print(f"  gate: E(10, 31) = {E[9]} (F(31) = 58)")
        print(f"  [{time.time() - T0:.0f} s]", flush=True)


# --------------------------------------------------------------------------------------------- part SL
def slices_at(d, n, tmax):
    """Slices t = 3..tmax at lap n. Window i = gaps i..i+t; inner gaps i+1..i+t-1 follow a comb of lap n."""
    N = len(d)
    e = d % n
    e1 = np.roll(e, -1)
    e2 = np.roll(e, -2)
    ok = (e1 == 0) | (e2 == 0) | ((e1.astype(np.uint16) + e2) % n == 0)
    idx = np.flatnonzero(ok)
    del ok
    a1 = e1[idx].astype(np.int64)
    a2 = e2[idx].astype(np.int64)
    del e1, e2
    last = np.where(a2 != 0, a2, a1)
    tot = d[idx].astype(np.int64) + d[(idx + 1) % N] + d[(idx + 2) % N] + d[(idx + 3) % N]
    out = {}
    t = 3
    while len(idx):
        mx = int(tot.max())
        w = np.flatnonzero(tot == mx)
        i = int(idx[w[0]])
        out[t] = (mx, len(w), len(idx), [int(x) for x in d[(i + np.arange(t + 1)) % N]])
        if t == tmax:
            break
        t += 1
        cur = e[(idx + t - 1) % N].astype(np.int64)
        keep = (cur == 0) | (last == 0) | ((cur + last) % n == 0)
        idx, cur, last, tot = idx[keep], cur[keep], last[keep], tot[keep]
        last = np.where(cur != 0, cur, last)
        tot = tot + d[(idx + t) % N]
    return out


def part_sl(cache_dir):
    tmax = 9
    for q in PR:
        P, first, d = gaps(q, cache_dir)
        N = len(d)
        F = int(d.max())
        s = d.astype(np.int16)
        s2 = s + np.roll(s, -1)
        s3 = s2 + np.roll(s, -2)
        F2, F3 = int(s2.max()), int(s3.max())
        m2 = int(np.minimum(s, np.roll(s, -1)).max())
        mx3 = np.maximum(np.maximum(s, np.roll(s, -1)), np.roll(s, -2))
        m3 = int((s3 - mx3).max())
        i2 = int(np.argmax(s2))
        i3 = int(np.argmax(s3))
        w2 = [int(x) for x in d[(i2 + np.arange(2)) % N]]
        w3 = [int(x) for x in d[(i3 + np.arange(3)) % N]]
        c2, c3 = int((s2 == F2).sum()), int((s3 == F3).sum())
        del s, s2, s3, mx3
        nm = n_min(q)
        laps = admissible(q, 2 * F)
        print(f"q = {q}: F = {F}, F_2 = {F2} ({c2} stretches, e.g. {w2}), F_3 = {F3} ({c3}, e.g. {w3}); "
              f"gates {F == FQ[q]}, {F2 == F2Q[q]}, {F3 == F3Q[q]}")
        print(f"  least admissible lap {nm}; admissible laps to 2F: {laps}")
        print(f"  largest smaller gap of an adjacent pair: {m2}; largest (sum - largest) of a triple: {m3}; "
              f"hard case of slice 1 present: {m2 > nm}; of slice 2: {m3 > nm}")
        print(f"  slice 1: F_2 - F - n_min = {F2 - F - nm};  slice 2: F_3 - F - n_min = {F3 - F - nm}")
        best = {}
        gate_bad = 0
        for n in laps + ([30] if q == 29 else []):
            out = slices_at(d, n, tmax)
            if q <= 23:
                E0, G, HT = comb(d, P, n)
                top = max(E0, int(G.max()))
                sl_top = max([F2, F3] + [v[0] for v in out.values()])
                if top != sl_top:
                    gate_bad += 1
                    print(f"   GATE DIFFERENCE at lap {n}: comb {top}, slices {sl_top}")
            if n == 30:
                print(f"  lap 30 (shares row 5): F + n = {F + 30}; slice 1: {F2 - F - 30}; slice 2: {F3 - F - 30}; " +
                      "; ".join(f"slice {t}: {v[0] - F - 30} {v[3]}" for t, v in sorted(out.items())))
                continue
            for t, v in out.items():
                mg = v[0] - F - n
                if t not in best or mg > best[t][0]:
                    best[t] = (mg, n, v[3], v[1], v[2])
        for t in sorted(best):
            mg, n, word, cnt, pop = best[t]
            inner = [x % n for x in word[1:-1]]
            print(f"  slice {t}: closest margin {mg} at lap {n}: word {word} ({cnt} stretches at the maximum, "
                  f"{pop} stretches in the slice at that lap), inner gaps mod n {inner}")
        if q <= 23:
            print(f"  gate against the comb routine (largest E per lap = largest slice): differences {gate_bad}")
        print(f"  largest number of hits with a stretch on an admissible lap: "
              f"{max(best) if best else 2}{' (the scan stops at 9)' if best and max(best) == tmax else ''} "
              f"[{time.time() - T0:.0f} s]", flush=True)


# ---------------------------------------------------------------------------------------------- part X
def part_x():
    M = 128
    chunk = 1 << 26
    for q in PR:
        rows = rows_of(q)
        P = math.prod(rows)
        F, F2 = FQ[q], F2Q[q]
        nm = n_min(q)
        SZ = 128
        H = np.zeros(SZ * SZ, dtype=np.int64)       # (S, loss of the best row)
        HT = np.zeros(SZ * SZ, dtype=np.int64)      # (S, loss of the top row)
        HC = np.zeros(SZ * SZ, dtype=np.int64)      # (S, min(loss, smaller gap))
        HB = np.zeros(64, dtype=np.int64)           # best row, stretches longer than F
        HN = np.zeros(SZ * 16, dtype=np.int64)      # (S, number of rows with no column of their own in the stretch)
        maxW, n_open = 0, 0
        ex = None
        for c0 in range(0, P, chunk):
            ln = min(chunk, P - c0)
            lo = c0 - M
            tot = ln + 2 * M
            cnt = np.zeros(tot, dtype=np.uint8)
            for p in rows:
                for r in (u(p), p - u(p)):
                    cnt[(r - lo) % p::p] += 1
            opn = np.flatnonzero(cnt == 0)
            i0, i1 = np.searchsorted(opn, M), np.searchsorted(opn, M + ln)
            o, om, op = opn[i0:i1], opn[i0 - 1:i1 - 1], opn[i0 + 1:i1 + 1]
            g0, g1 = o - om, op - o
            S = g0 + g1
            sole = cnt == 1
            W = np.zeros(len(o), dtype=np.int64)
            best = np.zeros(len(o), dtype=np.int64)
            free = np.zeros(len(o), dtype=np.int64)
            wtop = None
            for p in rows:
                mask = np.zeros(tot, dtype=bool)
                for r in (u(p), p - u(p)):
                    s0 = (r - lo) % p
                    mask[s0::p] = sole[s0::p]
                sp = np.flatnonzero(mask)
                j = np.searchsorted(sp, o)
                left = np.maximum(sp[np.maximum(j - 1, 0)], om)
                left = np.where(j > 0, left, om)
                right = np.minimum(sp[np.minimum(j, len(sp) - 1)], op)
                right = np.where(j < len(sp), right, op)
                w = right - left
                free += (w == S)
                upd = w > W
                best[upd] = p
                W[upd] = w[upd]
                if p == q:
                    wtop = w
            loss = S - W
            n_open += len(o)
            maxW = max(maxW, int(W.max()))
            H += np.bincount(S * SZ + loss, minlength=SZ * SZ)
            HT += np.bincount(S * SZ + (S - wtop), minlength=SZ * SZ)
            HC += np.bincount(S * SZ + np.minimum(loss, np.minimum(g0, g1)), minlength=SZ * SZ)
            HN += np.bincount(S * 16 + free, minlength=SZ * 16)
            HB += np.bincount(best[S > F], minlength=64)
            i = int(np.argmax(loss))
            if ex is None or int(loss[i]) > ex[0]:
                ex = (int(loss[i]), lo + int(o[i]), int(g0[i]), int(g1[i]), int(W[i]), int(best[i]))
        H, HT, HC, HN = H.reshape(SZ, SZ), HT.reshape(SZ, SZ), HC.reshape(SZ, SZ), HN.reshape(SZ, 16)

        def top(Hm, rows_sel=None):
            sub = Hm if rows_sel is None else Hm[rows_sel]
            return int(np.flatnonzero(sub.sum(axis=0))[-1])

        def low(Hm, rows_sel):
            return int(np.flatnonzero(Hm[rows_sel].sum(axis=0))[0])

        long_ = slice(F + 1, SZ)
        n_long = int(H[long_].sum())
        print(f"q = {q}: {n_open:,} stretches of two gaps; gate: openings {n_open == math.prod(p - 2 for p in rows)}, "
              f"largest window W = {maxW} (F = {F}; EX1 holds: {maxW <= F})")
        print(f"  largest loss S - W: best row {top(H)}, top row {top(HT)}; stretches with loss above q: "
              f"{int(H[:, q + 1:].sum())}; above n_min = {nm}: {int(H[:, nm + 1:].sum())}")
        print(f"  largest loss, example: loss {ex[0]} at hit {ex[1]:,}, gaps ({ex[2]}, {ex[3]}), W = {ex[4]} by row {ex[5]}")
        print(f"  largest of min(loss, smaller gap): {top(HC)}")
        print(f"  stretches longer than F: {n_long:,}; with a row that has no column of its own: "
              f"{int(HN[long_, 1:].sum())}; loss between {low(H, long_) if n_long else '-'} and "
              f"{top(H, long_) if n_long else '-'}; best row counts "
              f"{ {p: int(HB[p]) for p in rows if HB[p]} }")
        rec = {int(l): int(H[F2, l]) for l in np.flatnonzero(H[F2])}
        rect = {int(l): int(HT[F2, l]) for l in np.flatnonzero(HT[F2])}
        print(f"  F_2-record stretches (S = {F2}, F_2 - F = {F2 - F}): loss of the best row {rec}; of the top row {rect}")
        prof = []
        for Sv in range(max(F - 4, 2), F2 + 1):
            if H[Sv].sum():
                ls = np.flatnonzero(H[Sv])
                prof.append(f"{Sv}: {int(ls[0])}..{int(ls[-1])}")
        print(f"  loss range by stretch length S: " + "; ".join(prof))
        print(f"  [{time.time() - T0:.0f} s]", flush=True)


def detail(q, hit):
    """One stretch from the definition: the gaps around the hit and, per row, the columns that row alone strikes."""
    rows = rows_of(q)
    lo = hit - 1
    while strikers(lo, rows):
        lo -= 1
    hi = hit + 1
    while strikers(hi, rows):
        hi += 1
    st = {c: strikers(c, rows) for c in range(lo + 1, hi)}
    print(f"  stretch at hit {hit:,} of the machine 5..{q}: gaps ({hit - lo}, {hi - hit})")
    for p in rows:
        own = [c - hit for c in st if st[c] == [p]]
        left = max([x for x in own if x < 0], default=lo - hit)
        right = min([x for x in own if x > 0], default=hi - hit)
        print(f"    row {p}: columns of its own at offsets {own}; window {right - left}; loss {hi - lo - (right - left)}")


if __name__ == "__main__":
    part = sys.argv[1]
    cache = sys.argv[2] if len(sys.argv) > 2 else None
    if part == "F":
        part_f(cache)
    elif part == "SL":
        part_sl(cache)
    elif part == "X":
        part_x()
    elif part == "D":
        detail(int(sys.argv[2]), int(sys.argv[3]))
