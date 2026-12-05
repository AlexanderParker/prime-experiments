"""Session 50, line S: an unstick round at the brick, then one test.

Column c is struck by row p iff p | 6c - 1 or p | 6c + 1, i.e. c = +-6^(-1) mod p. An opening is a column no row
strikes. F = largest gap between consecutive openings; F_k = largest sum of k consecutive gaps.

Parts (first argument):
  J   the owner's run J from the definition: the three stored stretches above 29 (big integers, no sieve):
      windows by row, one moved row (every phase), two moved rows (every pair, every pair of phases), and the
      check of K on every configuration of two moved rows.
  N   the owner's N: the laps that share no factor with a row, from lap 2 up; the least lap from which the step
      holds; the slice that fails at the last lap below it. Second argument: cache folder (machine 5..29).
  A   the array F_k(q), k = 1..12, q = 5..29 (material of item 3). Second argument: cache folder.
"""
import math
import sys
import time

import numpy as np

import session49 as s49

ALL = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67]
FQ = {5: 2, 7: 5, 11: 7, 13: 11, 17: 18, 19: 25, 23: 34, 29: 43, 31: 58, 37: 88, 41: 91, 43: 103, 47: 118,
      53: 145, 59: 161, 61: 180, 67: 214}
T0 = time.time()


def u(p):
    return pow(6, -1, p)


def strikers(c, rows):
    return [p for p in rows if (6 * c - 1) % p == 0 or (6 * c + 1) % p == 0]


# ---------------------------------------------------------------------------------------------- part J
# (machine top row, row of the stored record that holds the stretch, J of that record, stored start,
#  offsets from the first struck column of: left opening, hit, right opening)
STORED = [
    (43, 47, 117, 54902277074690098, -1, 84, 115),
    (53, 59, 160, 247344541058571239023, -1, 32, 150),
    (59, 61, 179, 13169725611018917022346, 14, 116, 179),
]
OWNER = {
    43: dict(gaps=(85, 31), one=(91, 29), two=95),
    53: dict(gaps=(33, 118), best_window=77, one=(95, 19), two=(121, (19, 43))),
    59: dict(gaps=(102, 63), windows=[15, 16, 7, 13, 40, 19, 69, 58, 124, 83, 68, 86, 65, 35, 118],
             two=(138, (37, 59))),
}


def nearest_open(struck, h):
    """Rows of struck (bool, shape (k, W)); for each row the nearest False left and right of column index h."""
    left = struck[:, :h][:, ::-1]
    right = struck[:, h + 1:]
    assert (~left).any(axis=1).all() and (~right).any(axis=1).all(), "window too short"
    dl = np.argmin(left, axis=1) + 1
    dr = np.argmin(right, axis=1) + 1
    return dl, dr


def part_j():
    ndiff = 0
    for q, r, J, s0, off_l, off_h, off_r in STORED:
        rows_r = [p for p in ALL if p <= r]
        rows = [p for p in ALL if p <= q]
        F = FQ[q]
        s = None
        for cand in (s0, s0 + 1, s0 - 1):
            if (not strikers(cand - 1, rows_r) and not strikers(cand + J, rows_r)
                    and all(strikers(c, rows_r) for c in range(cand, cand + J))):
                s = cand
                break
        assert s is not None, "the stored start is not a record run"
        # the openings of the machine 5..q inside the record, from the definition
        opens = [c - s for c in range(s - 1, s + J + 1) if not strikers(c, rows)]
        lo, h, hi = s + off_l, s + off_h, s + off_r
        i = opens.index(off_h)
        ok = opens[i - 1] == off_l and opens[i + 1] == off_r
        g0, g1 = h - lo, hi - h
        S = g0 + g1
        print(f"machine 5..{q} (inside the stored record of {r}, start {s}): openings of 5..{q} at offsets {opens}")
        print(f"  stretch: gaps ({g0}, {g1}), S = {S}, F({q}) = {F}; three consecutive openings: {ok}; "
              f"owner's gaps {OWNER[q]['gaps']}: {'same' if (g0, g1) == OWNER[q]['gaps'] else 'DIFFERENT'}")
        ndiff += (not ok) + ((g0, g1) != OWNER[q]["gaps"])

        B = F + 40
        W = 2 * B + 1
        base = h - B                                   # column of index 0; the hit has index B
        idx = np.arange(W)
        masks = {}                                     # masks[p][t]: row p with its comb moved by t columns
        for p in rows:
            b = base % p
            res = (b + idx[None, :] - np.arange(p)[:, None]) % p
            masks[p] = (res == u(p)) | (res == p - u(p))
        cnt = np.zeros(W, dtype=np.int64)
        for p in rows:
            cnt += masks[p][0]
        old_open = cnt == 0
        assert old_open[B] and old_open[B - g0] and old_open[B + g1]
        assert not old_open[B - g0 + 1:B].any() and not old_open[B + 1:B + g1].any()

        # windows of EX1 (the nearest columns each row alone strikes, inside the stretch)
        wins, own_all = [], {}
        for p in rows:
            own = np.flatnonzero(masks[p][0] & (cnt == 1)) - B
            own = [int(x) for x in own if -g0 < x < g1]
            own_all[p] = own
            L = max([x for x in own if x < 0], default=-g0)
            R = min([x for x in own if x > 0], default=g1)
            wins.append(R - L)
        print(f"  windows by row {rows[0]}..{rows[-1]}: {wins}; best {max(wins)} "
              f"(row {rows[int(np.argmax(wins))]}); needed for the lap {r}: S - {r} = {S - r}")
        if "windows" in OWNER[q]:
            same = wins == OWNER[q]["windows"]
            ndiff += not same
            print(f"    owner's windows: {'same' if same else 'DIFFERENT ' + str(OWNER[q]['windows'])}")
        if "best_window" in OWNER[q]:
            same = max(wins) == OWNER[q]["best_window"]
            ndiff += not same
            print(f"    owner's best window {OWNER[q]['best_window']}: {'same' if same else 'DIFFERENT'}")

        # one moved row, every phase (the second tooth is counted because the whole comb is moved)
        best1 = {}
        for p in rows:
            others = (cnt - masks[p][0]) > 0
            struck = others[None, :] | masks[p]                # (p, W), row t = comb moved by t
            hitrows = np.flatnonzero(struck[:, B])
            dl, dr = nearest_open(struck[hitrows], B)
            g = dl + dr
            j = int(np.argmax(g))
            best1[p] = (int(g[j]), int(hitrows[j]), -int(dl[j]), int(dr[j]))
            assert int(g.max()) <= F, "a built gap is longer than F"
        b1 = max(best1.values())[0]
        r1 = [p for p in rows if best1[p][0] == b1]
        print(f"  one moved row, every phase: best gap by row {[best1[p][0] for p in rows]}")
        print(f"    best {b1} by row {r1} (gap from offset {best1[r1[0]][2]} to {best1[r1[0]][3]}), loss {S - b1} "
              f"against q = {q}")
        if "one" in OWNER[q]:
            same = (b1, r1[0]) == OWNER[q]["one"] and len(r1) == 1
            ndiff += not same
            print(f"    owner: {OWNER[q]['one'][0]} by row {OWNER[q]['one'][1]}: {'same' if same else 'DIFFERENT'}")

        # two moved rows, every pair, every pair of phases; and the check of K on every configuration
        cs_open = np.concatenate(([0], np.cumsum(old_open)))
        best2 = (0,)
        k_cases = k_bad = k_out = k_out_gain = 0
        n_conf = 0
        for a in range(len(rows)):
            p1 = rows[a]
            for bb in range(a + 1, len(rows)):
                p2 = rows[bb]
                outside = (cnt - masks[p1][0] - masks[p2][0]) > 0
                cs_u = np.concatenate(([0], np.cumsum(~outside)))
                one_best = max(best1[p1][0], best1[p2][0])
                for t1 in range(p1):
                    struck = outside[None, :] | masks[p1][t1][None, :] | masks[p2]
                    hitrows = np.flatnonzero(struck[:, B])
                    if len(hitrows) == 0:
                        continue
                    dl, dr = nearest_open(struck[hitrows], B)
                    g = dl + dr
                    n_conf += len(g)
                    assert int(g.max()) <= F, "a built gap is longer than F"
                    j = int(np.argmax(g))
                    if int(g[j]) > best2[0]:
                        best2 = (int(g[j]), p1, t1, p2, int(hitrows[j]), -int(dl[j]), int(dr[j]))
                    # K: the interval I = the interior of the built gap; U = its columns no row outside the pair
                    # strikes; old openings in I.
                    li, ri = B - dl, B + dr                    # indices of the ends of the built gap
                    nU = cs_u[ri] - cs_u[li + 1]
                    nO = cs_open[ri] - cs_open[li + 1]
                    few = nU <= 2
                    inside = few & (nO == 1)
                    k_cases += int(inside.sum())
                    k_bad += int((inside & (g > one_best)).sum())
                    k_out += int((few & (nO > 1)).sum())
                    k_out_gain += int((few & (nO > 1) & (g > one_best)).sum())
        g2, p1, t1, p2, t2, a_, b_ = best2
        print(f"  two moved rows, every pair and every pair of phases ({n_conf:,} configurations that strike the hit):")
        print(f"    best gap {g2} by rows {p1} and {p2} (from offset {a_} to {b_}), loss {S - g2}; "
              f"built gaps above F = {F}: 0 (gate)")
        ow = OWNER[q]["two"]
        if isinstance(ow, tuple):
            same = g2 == ow[0] and (p1, p2) == ow[1]
            print(f"    owner: {ow[0]} by rows {ow[1]}: {'same' if same else 'DIFFERENT'}")
        else:
            same = g2 == ow
            print(f"    owner: {ow}: {'same' if same else 'DIFFERENT'}")
        ndiff += not same
        # the reopened columns of the best configuration and the row that strikes two of them
        outside = (cnt - masks[p1][0] - masks[p2][0]) > 0
        U = [int(x) - B for x in np.flatnonzero(~outside) if a_ < int(x) - B < b_]
        by = {}
        for x in U:
            w = [p for p, t in ((p1, t1), (p2, t2)) if masks[p][t][x + B]]
            by[x] = w
        print(f"    columns of the built gap that no row outside the pair strikes: {U}")
        for p in (p1, p2):
            mine = [x for x in U if p in by[x]]
            ap = (2 * u(p)) % p
            rel = []
            for i_ in range(len(mine)):
                for j_ in range(i_ + 1, len(mine)):
                    dd = (mine[j_] - mine[i_]) % p
                    rel.append("same class" if dd == 0 else ("a_p apart" if dd in (ap, p - ap) else "ERROR"))
            print(f"      row {p} (a_p = {ap}) strikes {mine}: {sorted(set(rel)) if rel else 'one column'}")
        print(f"    check of K: configurations whose built gap holds at most 2 such columns and no old opening "
              f"but the hit: {k_cases:,}; of them longer than the best one-row gap of both rows: {k_bad}")
        print(f"    (outside the hypothesis as read: at most 2 such columns and a second old opening inside: "
              f"{k_out:,}; of them longer than the best one-row gap of both rows: {k_out_gain})")
        print(f"  [{time.time() - T0:.0f} s]", flush=True)
    print(f"J: differences from the owner's numbers: {ndiff}")


# ---------------------------------------------------------------------------------------------- part N
def part_n(cache):
    print("N: laps that share no prime factor with a row, from lap 2 to F_2(q); E = largest stretch on a comb")
    owner = {11: 9, 13: 16, 17: 12, 19: 16, 23: 18}
    ndiff = 0
    for q in s49.PR:
        rows = s49.rows_of(q)
        P, first, d = s49.gaps(q, cache)
        N = len(d)
        F, F2, F3 = s49.FQ[q], s49.F2Q[q], s49.F3Q[q]
        top = F2 if q <= 23 else 30                    # machine 29: the laps 31..86 are on record (session 49)
        laps = [n for n in range(2, top + 1) if math.gcd(n, P) == 1]
        V = {}
        for n in laps:
            if n < F3 - F:
                V[n] = "x"                            # slices 1 or 2 already exceed: F_3 > F + n
                continue
            if q <= 23:
                E0, G, HT = s49.comb(d, P, n)
                E = "inf" if G is None else max(E0, int(G.max()))
            else:
                E0, G, table, hot = s49.comb_seg(d, n)
                E = max(E0, int(G.max()))
            V[n] = E
        breaks = [n for n in laps if isinstance(V[n], str) or V[n] > F + n]
        thr = min(n for n in laps + [top + 1] if all(m not in breaks for m in laps if m >= n))
        if q == 29 and thr == top + 1:
            thr = 31
        last = max(breaks) if breaks else None
        line = ", ".join(f"{n}:{V[n] if isinstance(V[n], str) else V[n] - F - n}" for n in laps)
        print(f"q = {q}: F = {F}, F_2 - F = {F2 - F}, F_3 - F = {F3 - F}; laps and E - F - n "
              f"(x = F_3 > F + n): {line}")
        print(f"  the step holds from lap {thr} on (laps above F_2 = {F2} are forced); q = {q}; "
              f"last lap with an exception: {last}")
        if q in owner:
            same = owner[q] == thr
            ndiff += not same
            print(f"  owner's threshold {owner[q]}: {'same' if same else 'DIFFERENT'}")
        if last is not None:
            sl = {1: F2, 2: F3}
            out = s49.slices_at(d, last, 12)
            for t, v in out.items():
                sl[t] = v[0]
            over = {t: v - F - last for t, v in sl.items() if v > F + last}
            words = {t: out[t][3] for t in over if t in out}
            print(f"  at lap {last}: slices over the bound (hits: excess) {over}; words {words}")
        print(f"  [{time.time() - T0:.0f} s]", flush=True)
    print(f"N: differences from the owner's thresholds: {ndiff}")


# ---------------------------------------------------------------------------------------------- part A
def part_a(cache):
    print("A: the array F_k(q), k = 1..12 (largest sum of k consecutive gaps)")
    K = 12
    tab = {}
    for q in s49.PR:
        P, first, d = s49.gaps(q, cache)
        acc = np.zeros(len(d), dtype=np.int16)
        row = []
        for k in range(1, K + 1):
            acc += np.roll(d, -(k - 1))
            row.append(int(acc.max()))
        tab[q] = row
        print(f"q = {q}: F_k = {row}  [{time.time() - T0:.0f} s]", flush=True)
    print("gates (cards): machine 23 F_2..F_6 = 39, 50, 58, 65, 77:", tab[23][1:6] == [39, 50, 58, 65, 77],
          "; machine 29 F_2..F_6 = 55, 65, 70, 85, 90:", tab[29][1:6] == [55, 65, 70, 85, 90])
    print("holes e_k(q) = F_(k+1) - F_k:")
    for q in s49.PR:
        print(f"  q = {q}: {[tab[q][k] - tab[q][k - 1] for k in range(1, K)]}")
    print("lift defect F_k(q') - F_(k+1)(q) (>= 0 by the deletion ladder):")
    for q, qn in zip(s49.PR, s49.PR[1:]):
        print(f"  {q} -> {qn}: {[tab[qn][k] - tab[q][k + 1] for k in range(K - 1)]}")
    print("value of the new row at depth k, F_k(q') - F_k(q), against q':")
    for q, qn in zip(s49.PR, s49.PR[1:]):
        print(f"  {q} -> {qn}: {[tab[qn][k] - tab[q][k] for k in range(K)]}")


# ---------------------------------------------------------------------------------------------- part W
def part_w(q, n, cache):
    """The longest stretch per number of hits at one lap of one machine, with a word."""
    P, first, d = s49.gaps(q, cache)
    F = s49.FQ[q]
    out = s49.slices_at(d, n, 9)
    print(f"machine 5..{q}, lap {n}: F + n = {F + n}; slice 1: {s49.F2Q[q]}; slice 2: {s49.F3Q[q]}; " +
          "; ".join(f"slice {t}: {v[0]} {v[3]} ({v[1]} stretches)" for t, v in sorted(out.items())))


# ---------------------------------------------------------------------------------------------- part Q
def part_q():
    """Idea 2 of session 48 at the six stored records: the tooth positions of the top row in order (the axis of the
    cofactor k: 6c + s = q k), each a hit (no old row strikes it) or a pad with the old rows that strike it."""
    cert = {43: (102, 2042071875419561), 47: (117, 54902277074690098), 53: (144, 1249461754311661376),
            59: (160, 247344541058571239023), 61: (179, 13169725611018917022346),
            67: (213, 57893748420785405877249)}
    for q, (J, s0) in cert.items():
        rows = [p for p in ALL if p <= q]
        old = rows[:-1]
        s = next(c for c in (s0, s0 + 1, s0 - 1) if not strikers(c - 1, rows) and not strikers(c + J, rows)
                 and all(strikers(x, rows) for x in range(c, c + J)))
        word = []
        for off in range(-1, J + 1):
            c = s + off
            for sg in (1, -1):
                if (6 * c + sg) % q == 0:
                    k = (6 * c + sg) // q
                    st = strikers(c, old)
                    word.append((off, "+" if k % 6 == 1 else "-", st))
        txt = [f"{off}{sg} {'hit' if not st else 'pad ' + str(st)}" for off, sg, st in word]
        hits = [off for off, sg, st in word if not st]
        pads = [st for off, sg, st in word if st]
        print(f"record of {q} (J = {J}): tooth positions (offset, cofactor class mod 6, state): " + "; ".join(txt))
        print(f"   hits {len(hits)}, pads {len(pads)}; smallest row on each pad: {[min(st) for st in pads]}; "
              f"laps from the first hit to the last: {(hits[-1] - hits[0]) / q:.2f}")


# ---------------------------------------------------------------------------------------------- part T
def twin_tau(p):
    a = (2 * u(p)) % p
    return min(a, p - a)


def machine_gaps(rows, tau):
    """Two-class machine: row p strikes the classes 0 and tau_p (mod p). Cyclic gap sequence of one period."""
    P = math.prod(rows)
    struck = np.zeros(P, dtype=bool)
    for p, t in zip(rows, tau):
        struck[0::p] = True
        struck[t::p] = True
    o = np.flatnonzero(~struck)
    return P, np.diff(o, append=o[0] + P)


def el_of(rows, tau, want_word=False):
    q = rows[-1]
    P, d = machine_gaps(rows, tau)
    N = len(d)
    F = int(d.max())
    s2 = d + np.roll(d, -1)
    s3 = s2 + np.roll(d, -2)
    F2, F3 = int(s2.max()), int(s3.max())
    nm = s49.n_min(q)
    worst = max(F2 - F - nm, F3 - F - nm)          # slices 1 and 2 at the least admissible lap
    at = (nm, "slice 1 or 2")
    for n in range(q + 1, F2 + 1):                  # above F_2 the bound is forced (owner's M)
        if math.gcd(n, P) != 1:
            continue
        E0, G, HT = s49.comb(d, P, n)
        E = 10 ** 6 if G is None else max(E0, int(G.max()))
        if E - F - n > worst:
            worst, at = E - F - n, (n, "comb")
    word = None
    if want_word and at[1] == "comb":
        out = s49.slices_at(d, at[0], 9)
        t = max(out, key=lambda k: out[k][0])
        word = (t, out[t][0], out[t][3])
    return N, F, F2, F3, worst, at, word


def part_t(q, i0=None, i1=None, last=None, lo=0, hi=None):
    import itertools
    rows = [p for p in s49.PR if p <= q]
    nm = s49.n_min(q)
    twin = tuple(twin_tau(p) for p in rows)
    vecs = list(itertools.product(*[range(1, (p - 1) // 2 + 1) for p in rows]))
    if last is not None:                            # the vectors whose last row has tooth distance `last`, sliced
        vecs = [v for v in vecs if v[-1] == last][lo:hi]
    elif i0 is not None and i1 is None:             # keep the vectors whose last row has tooth distance i0
        vecs = [v for v in vecs if v[-1] == i0]
    elif i0 is not None:
        vecs = vecs[i0:i1]
    nopen = math.prod(p - 2 for p in rows)
    res = []
    for tau in vecs:
        N, F, F2, F3, worst, at, _ = el_of(rows, tau)
        assert N == nopen
        res.append((tau, F, F2, F3, worst, at))
    Fs = [r[1] for r in res]
    holes = [r[2] - r[1] for r in res]
    two = [r[3] - r[1] for r in res]
    worsts = [r[4] for r in res]
    exc = [r for r in res if r[4] > 0]
    print(f"q = {q}: {len(res):,} two-class machines on the rows 5..{q} (n_min = {nm}; twin vector {twin})")
    tw = [r for r in res if r[0] == twin]
    if tw:
        r = tw[0]
        print(f"  gate, twin vector: F = {r[1]}, F_2 = {r[2]}, F_3 = {r[3]}, closest margin {r[4]} at {r[5]}; "
              f"record: {s49.FQ[q]}, {s49.F2Q[q]}, {s49.F3Q[q]}")
    print(f"  F from {min(Fs)} to {max(Fs)}; hole F_2 - F: largest {max(holes)} (BRICK* holds: {max(holes) <= nm}); "
          f"F_3 - F: largest {max(two)} (S2* holds: {max(two) <= nm})")
    hist = {}
    for w in worsts:
        hist[w] = hist.get(w, 0) + 1
    print(f"  closest margin E - F - n over the laps above q, machines per value: "
          f"{dict(sorted(hist.items(), reverse=True))}")
    if tw:
        print(f"  machines with a closer margin than the twin machine ({tw[0][4]}): "
              f"{sum(1 for w in worsts if w > tw[0][4])} of {len(res)}")
    print(f"  machines with an exception: {len(exc)}; in slice 1 or 2: {sum(1 for r in exc if r[5][1] != 'comb')}")
    off = {}
    for r in exc:
        k = sum(1 for t, t0 in zip(r[0], twin) if t != t0)
        off[k] = off.get(k, 0) + 1
    print(f"  exceptions by the number of rows off the twin distance: {dict(sorted(off.items()))}")
    one = [(r[0], r[4], r[5][0]) for r in res
           if sum(1 for t, t0 in zip(r[0], twin) if t != t0) == 1]
    print(f"  machines that differ from the twin machine in one row (vector, closest margin, lap): {one}")
    s2bad = [(r[0], r[1], r[3]) for r in res if r[3] - r[1] > nm]
    print(f"  machines with F_3 - F above n_min (vector, F, F_3): {s2bad[:8]}")
    for r in sorted(exc, key=lambda r: -r[4])[:12]:
        _, _, _, _, _, _, word = el_of(rows, r[0], want_word=True)
        diff = [p for p, t, t0 in zip(rows, r[0], twin) if t != t0]
        print(f"    tau = {r[0]}: F = {r[1]}, F_2 = {r[2]}, F_3 = {r[3]}, excess {r[4]} at lap {r[5][0]} ({r[5][1]}); "
              f"word {word}; rows off the twin distance: {diff}")
    if exc:
        byrow = {p: {} for p in rows}
        for r in exc:
            for p, t in zip(rows, r[0]):
                byrow[p][t] = byrow[p].get(t, 0) + 1
        print(f"  exceptions by tooth distance of each row: {byrow}")
        bylap = {}
        for r in exc:
            bylap[r[5]] = bylap.get(r[5], 0) + 1
        print(f"  exceptions by (lap, kind): {bylap}")
    big = sorted(res, key=lambda r: -(r[2] - r[1]))[:3]
    print(f"  largest holes: {[(r[0], r[1], r[2]) for r in big]}")
    print(f"  [{time.time() - T0:.0f} s]", flush=True)


def part_t23():
    """Rows 5..23 with the tooth distance D/m (mod p) in every row: the pair machines of other progressions."""
    rows = [p for p in s49.PR if p <= 23]
    nm = s49.n_min(23)
    lst = [(1, 3), (2, 3), (1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (1, 2), (3, 2), (4, 3), (1, 4), (3, 4), (1, 6),
           (8, 1), (9, 1), (1, 9)]
    for D, m in lst:
        x = [(D * pow(m, -1, p)) % p for p in rows]
        tau = tuple(min(v, p - v) for v, p in zip(x, rows))
        N, F, F2, F3, worst, at, word = el_of(rows, tau, want_word=True)
        print(f"tooth distance {D}/{m}: tau = {tau}: F = {F}, F_2 = {F2}, F_3 = {F3}; hole {F2 - F}, "
              f"F_3 - F = {F3 - F} (n_min = {nm}); closest margin {worst} at {at}; word {word}  "
              f"[{time.time() - T0:.0f} s]", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    cache = sys.argv[2] if len(sys.argv) > 2 else None
    if part == "J":
        part_j()
    elif part == "N":
        part_n(cache)
    elif part == "A":
        part_a(cache)
    elif part == "W":
        part_w(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
    elif part == "Q":
        part_q()
    elif part == "T":
        if len(sys.argv) > 5:
            part_t(int(sys.argv[2]), last=int(sys.argv[3]), lo=int(sys.argv[4]), hi=int(sys.argv[5]))
        elif len(sys.argv) > 4:
            part_t(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        elif len(sys.argv) > 3:
            part_t(int(sys.argv[2]), int(sys.argv[3]))
        else:
            part_t(int(sys.argv[2]))
    elif part == "T23":
        part_t23()
