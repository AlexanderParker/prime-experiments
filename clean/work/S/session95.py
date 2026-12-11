"""Session 95 checks: the word end map, the same-word mirror start on every walk of the full leg trees, the
aligned twin pairs (both members reached, from different legs), the members reached from both legs."""
from collections import deque
from sympy import factorint, isprime

out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def T(x):
    return x ** 3 - 3 * x


def star(p):
    return p if p % 6 == 1 else -p


def kcol(m):
    assert (m - 1) % 6 == 0
    return -(m - 1) // 6


def v3(k):
    if k == 0:
        return 99
    e = 0
    while k % 3 == 0:
        k //= 3
        e += 1
    return e


AR = {}


def arrows(r):
    if r not in AR:
        AR[r] = sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)
    return AR[r]


def twin_above(r, L):
    return (r % 6 == 5 and isprime(r + 2) and r > L) or (r % 6 == 1 and isprime(r - 2) and r - 2 > L)


def word_consts(word):
    """S, g, C of a word of cofactor columns, head first: C(k :: w) = -g(w) k + (1 - 6k) C(w)."""
    S, g, C = 1, 1, 0
    for k in reversed(word):
        C = -g * k + (1 - 6 * k) * C
        S = (1 - 6 * k) * S
        g = -g
    return S, g, C


def back_walk(word, y):
    """Columns of the backward walk with the given word ending at column y (first column first)."""
    cols = [y]
    for k in reversed(word):
        cols.append(-(1 - 6 * k) * cols[-1] - k)
    return cols[::-1]


def row_at(k):
    m = 1 - 6 * k
    return abs(m) >= 5 and isprime(abs(m))


def walk_of(pth):
    ks = [kcol(star(p)) for p in pth]
    word = []
    for a, b in zip(pth, pth[1:]):
        m = 2 - star(a)
        assert m % star(b) == 0
        word.append(kcol(m // star(b)))
    return ks, word


def legs(n):
    X = 6 * n
    L = X - 1
    x = T(X)
    rowsN = sorted(p for p in factorint(x - 1) if p > L)
    rowsNp = sorted(p for p in factorint(x + 1) if p > L)
    return L, x, rowsN, rowsNp


def succ(r, L):
    if twin_above(r, L):
        return []
    return [q for q in arrows(r) if q > L]


def reach(starts, L):
    seen = set(starts)
    dq = deque(starts)
    while dq:
        s = dq.popleft()
        for q in succ(s, L):
            if q not in seen:
                seen.add(q)
                dq.append(q)
    return seen


def all_walks(starts, L, cap=20000):
    """Every simple walk from a start row to a twin end above L (twin rows stop)."""
    res = []
    stack = [[s] for s in starts]
    hit_cap = False
    while stack:
        p = stack.pop()
        r = p[-1]
        if twin_above(r, L):
            res.append(p)
            if len(res) >= cap:
                hit_cap = True
                break
            continue
        for q in succ(r, L):
            if q not in p:
                stack.append(p + [q])
    return res, hit_cap


def shortest(starts, target, L):
    par = {s: None for s in starts}
    dq = deque(starts)
    while dq:
        s = dq.popleft()
        if s == target:
            p = [s]
            while par[p[-1]] is not None:
                p.append(par[p[-1]])
            return p[::-1]
        for q in succ(s, L):
            if q not in par:
                par[q] = s
                dq.append(q)
    return None


twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]

# ---- Part 1 / 2: every walk in both legs
nwalk = 0
cap_hits = 0
exc_aff = exc_int = exc_back = 0
d0 = dpos = 0
xp_row = xp_chain = xp_level = xp_level_any = 0
cs_below = 0
near = 0
v3_same = 0
inst_level = []
examples_row = []
for n in twins:
    L, x, rN, rNp = legs(n)
    m1 = x // 6
    levelset = set(factorint(x - 1)) | set(factorint(x + 1))
    for leg, starts in (("N", rN), ("N'", rNp)):
        ws, hc = all_walks(starts, L)
        cap_hits += hc
        for pth in ws:
            nwalk += 1
            ks, word = walk_of(pth)
            if not word:
                d0 += 1
                continue
            dpos += 1
            S, g, C = word_consts(word)
            xs, y = ks[0], ks[-1]
            if S * y != g * xs + C:
                exc_aff += 1
            xp = -2 * g * C - xs
            bw = back_walk(word, -y)
            if bw[0] != xp:
                exc_back += 1
            if abs(C) < abs(S):
                cs_below += 1
            if abs(xp + xs) < abs(xs):
                near += 1
            if v3(xp) == v3(xs):
                v3_same += 1
            if row_at(xp):
                xp_row += 1
                if len(examples_row) < 3:
                    examples_row.append((n, leg, pth, word, xp, 1 - 6 * xp))
                if all(row_at(c) for c in bw):
                    xp_chain += 1
                if abs(1 - 6 * xp) in levelset:
                    xp_level_any += 1
                    if abs(1 - 6 * xp) > L:
                        xp_level += 1
                    inst_level.append((n, leg, pth, word, xp, 1 - 6 * xp))
say(f"walks: {nwalk} on {len(twins)} bases (cap hits {cap_hits}); depth 0 {d0}, depth >= 1 {dpos}")
say(f"1a: S y = g x + C on every walk of depth >= 1: exceptions {exc_aff}")
say(f"1d: the mirror start -2gC - x is the start of the backward walk from -y: exceptions {exc_back}")
say(f"2a: x' holds a signed prime {xp_row}; the whole mirror walk holds rows {xp_chain}; "
    f"x' is a prime of N N' above L {xp_level}, at any size {xp_level_any}")
say(f"2a mechanism: |C| < |S| on {cs_below} of {dpos}; |x' + x| < |x| (x' nearer the turned start than home) on "
    f"{near} of {dpos}; v3(x') = v3(x) on {v3_same} of {dpos}")
for e in examples_row:
    say(f"   instance x' row: base {e[0]} leg {e[1]} walk {e[2]} word {e[3]} x' = {e[4]} number {e[5]}")
for e in inst_level[:5]:
    say(f"   instance x' level prime: base {e[0]} leg {e[1]} walk {e[2]} word {e[3]} x' = {e[4]} number {e[5]}")

# ---- F1 (first found, BFS one parent per row from both legs together, as session 94)
f1 = {0: 0, 1: 0}
F3 = {"N": 0, "N'": 0, "both": 0}
pairs_reached = 0
aligned = []
both_members = []
for n in twins:
    L, x, rN, rNp = legs(n)
    RN, RNp = reach(rN, L), reach(rNp, L)
    endsN = {r for r in RN if twin_above(r, L)}
    endsNp = {r for r in RNp if twin_above(r, L)}
    ends = endsN | endsNp
    for e in ends:
        if e in endsN and e in endsNp:
            F3["both"] += 1
            both_members.append((n, e))
        elif e in endsN:
            F3["N"] += 1
        else:
            F3["N'"] += 1
    pairs = {}
    for e in ends:
        mp = (e + 1) // 6 if e % 6 == 5 else (e - 1) // 6
        pairs.setdefault(mp, []).append(e)
    pairs_reached += len(pairs)
    for mp, es in pairs.items():
        if len(es) == 2:
            aligned.append((n, mp))
say(f"F3: twin pairs above L reached {pairs_reached}; members from N leg only {F3['N']}, N' leg only {F3[chr(78) + chr(39)]}, "
    f"both legs {F3['both']}")
say(f"F4: pairs with both members reached {len(aligned)}")

# ---- Part 3: the aligned pairs
for n, mp in aligned:
    L, x, rN, rNp = legs(n)
    m1 = x // 6
    RN, RNp = reach(rN, L), reach(rNp, L)
    lo, up = 6 * mp - 1, 6 * mp + 1
    say(f"aligned pair: base {n} (L = {6 * n - 1}), level column m1 = {m1} (v3 {v3(m1)}), rows of N {rN}, rows of N' "
        f"{rNp}; twin pair ({lo}, {up}) at columns ({mp}, {-mp}) (v3 {v3(mp)})")
    for e in (lo, up):
        for leg, starts, R in (("N", rN, RN), ("N'", rNp, RNp)):
            if e in R:
                p = shortest(starts, e, L)
                ks, word = walk_of(p)
                S, g, C = word_consts(word)
                say(f"   member {e} from leg {leg}: walk {p} columns {ks} word {word} (S {S}, g {g}, C {C})")


say(f"3: the {len(aligned)} pairs with both members reached are the level pair itself (N and N' both prime): "
    f"{sum(1 for n, mp in aligned if mp == T(6 * n) // 6)} of {len(aligned)}")

# ---- Part 3: members reached from both legs: one walk seen twice, or two separate walks?
joined = sep = 0
join_kind = {}
inst_sep = []
inst_join = []
cross_bases = 0
tooth_join = 0
for n in twins:
    L, x, rN, rNp = legs(n)
    RN, RNp = reach(rN, L), reach(rNp, L)
    common = RN & RNp
    if common:
        cross_bases += 1
        # does the N leg contain a row of N' (partner tooth at the first step), or the N' leg a row of N?
        if (set(rNp) & RN) or (set(rN) & RNp):
            tooth_join += 1
for n, e in both_members:
    L, x, rN, rNp = legs(n)
    RN, RNp = reach(rN, L), reach(rNp, L)
    common = (RN & RNp) - {e}
    # ancestors of e
    anc = {r for r in common if e in reach([r], L)}
    pN = [r for r in RN if e in succ(r, L)]
    pNp = [r for r in RNp if e in succ(r, L)]
    if anc:
        joined += 1
        first = sorted(anc, key=lambda r: (r not in rN and r not in rNp, r))
        kind = "start row of one leg in the other" if (set(rNp) & anc) or (set(rN) & anc) else "joined below the starts"
        join_kind[kind] = join_kind.get(kind, 0) + 1
        if len(inst_join) < 3:
            inst_join.append((n, e, shortest(rN, e, L), shortest(rNp, e, L), sorted(anc)[:4]))
    else:
        sep += 1
        if len(inst_sep) < 6:
            inst_sep.append((n, e, shortest(rN, e, L), shortest(rNp, e, L), pN, pNp))
say(f"3 (iii): members reached from both legs {len(both_members)}: through a common row (one walk seen twice) "
    f"{joined}, through separate walks (no common row) {sep}; kinds of join {join_kind}")
say(f"   bases whose two legs share a row: {cross_bases}; of them with a start row of one leg inside the other leg "
    f"{tooth_join}")
for n, e, a, b, anc in inst_join:
    say(f"   joined: base {n}, member {e}: N walk {a}, N' walk {b}, common rows {anc}")
for n, e, a, b, pN, pNp in inst_sep:
    kA, wA = walk_of(a)
    kB, wB = walk_of(b)
    say(f"   separate: base {n}, member {e}: N walk {a} word {wA} columns {kA}; N' walk {b} word {wB} columns {kB}")

# ---- the meeting of the two legs: through which rows, at which depth, by the partner tooth?
meet_other = 0
depth_hist = {}
tooth_ok = tooth_bad = 0
nbases_meet = 0
inst_meet = []
for n in twins:
    L, x, rN, rNp = legs(n)
    RN, RNp = reach(rN, L), reach(rNp, L)
    common = RN & RNp
    if not common:
        continue
    nbases_meet += 1
    foreignN = set(rNp) & RN    # rows of N' reached by the N leg
    foreignNp = set(rN) & RNp   # rows of N reached by the N' leg
    down = reach(sorted(foreignN | foreignNp), L)
    if common - down:
        meet_other += 1
    for f, starts in [(f, rN) for f in foreignN] + [(f, rNp) for f in foreignNp]:
        p = shortest(starts, f, L)
        d = len(p) - 1
        depth_hist[d] = depth_hist.get(d, 0) + 1
        if d == 1:
            # partner tooth: starts p0 with -(Y-1) = p0* c (N) or Y+1 = p0* c (N'), c = 1 - 6t; arrow iff f | t
            p0 = p[0]
            Y = x
            num = -(Y - 1) if p0 in rN else (Y + 1)
            c = num // star(p0)
            assert num == star(p0) * c
            t = kcol(c)
            if t % f == 0:
                tooth_ok += 1
            else:
                tooth_bad += 1
            if len(inst_meet) < 4:
                inst_meet.append((n, p0, f, c, t))
say(f"meeting: bases whose legs share a row {nbases_meet}; with a shared row not below a level row reached by the "
    f"other leg {meet_other}")
say(f"   depth at which a level row of one leg is first reached by the other leg: {dict(sorted(depth_hist.items()))}")
say(f"   at depth 1, the partner tooth (the reached row divides t, the column of the cofactor): holds {tooth_ok}, "
    f"fails {tooth_bad}")
for n, p0, f, c, t in inst_meet:
    say(f"   instance: base {n}: level row {p0}, cofactor {c} at column t = {t} = {f} * {t // f}; level row {f} of the "
        f"other leg is an arrow of {p0}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session95_out.txt", "w"))

# t = 0 (the level number of the entering row's own leg is that row alone) against t != 0
t0 = tn = 0
inst_tn = []
for n in twins:
    L, x, rN, rNp = legs(n)
    RN, RNp = reach(rN, L), reach(rNp, L)
    for p0, R, other, num in [(p, RN, rNp, -(x - 1)) for p in rN] + [(p, RNp, rN, x + 1) for p in rNp]:
        c = num // star(p0)
        t = kcol(c)
        hits = [f for f in other if f in succ(p0, L)]
        if hits:
            if t == 0:
                t0 += 1
            else:
                tn += 1
                if len(inst_tn) < 4:
                    inst_tn.append((n, p0, c, t, hits))
say(f"   entering level rows: with t = 0 (the row is its whole level number) {t0}, with t != 0 {tn}")
for n, p0, c, t, hits in inst_tn:
    say(f"   instance t != 0: base {n}: level row {p0}, cofactor {c} = {dict(factorint(abs(c)))} at column t = {t}; "
        f"rows of the other level number dividing t: {hits}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session95_out.txt", "w"))

# ---- F1, F2 on the first-found trees (BFS from all level rows together, one parent per row, as session 94)
f1 = [0, 0]
f2 = [0, 0, 0, 0]
for n in twins:
    L, x, rN, rNp = legs(n)
    lv = sorted(rN + rNp)
    par = {p: None for p in lv}
    dq = deque(lv)
    order = []
    while dq:
        s = dq.popleft()
        order.append(s)
        for q in succ(s, L):
            if q not in par:
                par[q] = s
                dq.append(q)
    levelset = set(factorint(x - 1)) | set(factorint(x + 1))
    for s in order:
        if not twin_above(s, L):
            continue
        p = [s]
        while par[p[-1]] is not None:
            p.append(par[p[-1]])
        p = p[::-1]
        if len(p) == 1:
            f1[0] += 1
            continue
        f1[1] += 1
        ks, word = walk_of(p)
        S, g, C = word_consts(word)
        xp = -2 * g * C - ks[0]
        f2[0] += 1
        if row_at(xp):
            f2[1] += 1
            if all(row_at(c) for c in back_walk(word, -ks[-1])):
                f2[2] += 1
            if abs(1 - 6 * xp) in levelset:
                f2[3] += 1
say(f"F1 (first found): depth 0 {f1[0]}, depth >= 1 {f1[1]}; F2: x' integer {f2[0]} of {f1[1]}, holds a prime {f2[1]}, "
    f"whole mirror walk rows {f2[2]}, level prime {f2[3]}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session95_out.txt", "w"))
