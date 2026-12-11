"""Session 94 checks: v3 under the carry and the turn, the level mirror pair, escaping and stopped branches as
column chains, the end-separation keys, the cofactor-word test."""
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


def cplus(a, b):
    return a + b - 6 * a * b


AR = {}


def arrows(r):
    if r not in AR:
        AR[r] = sorted(q for q in factorint(abs(star(r) - 2)) if q >= 5)
    return AR[r]


def twin_member(r):
    return (r % 6 == 5 and isprime(r + 2)) or (r % 6 == 1 and isprime(r - 2))


def twin_above(r, L):
    return (r % 6 == 5 and isprime(r + 2) and r > L) or (r % 6 == 1 and isprime(r - 2) and r - 2 > L)


def stuck(r, L):
    return r > L and not twin_above(r, L) and all(q <= L for q in arrows(r))


# ---- F5 / 1b
exc = 0
for a in range(-200, 201):
    for b in range(-200, 201):
        if a and b and v3(a) != v3(b) and v3(cplus(a, b)) != min(v3(a), v3(b)):
            exc += 1
        if a and b and v3(cplus(a, b)) < min(v3(a), v3(b)):
            exc += 1
say(f"1b / F5: v3(a (+) b) = min when v3 a != v3 b, and >= min always, |a|, |b| <= 200: exceptions {exc}")

twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]

# ---- 1d: level pair columns
exc = 0
for n in twins:
    x = 6 * n
    for k in (1, 2, 3):
        x = T(x)
        assert x % 6 == 0
        if v3(x // 6) != v3(n) + k:
            exc += 1
say(f"1d: v3(m_k) = v3(n) + k for k = 1, 2, 3 on {len(twins)} bases: exceptions {exc}")


def split_cols(m):
    """Columns of the signed rows of m = 1 mod 6, with multiplicity."""
    cols = []
    for q, e in factorint(abs(m)).items():
        cols += [kcol(star(q))] * e
    return cols


def tree(n):
    X = 6 * n
    L = X - 1
    x = T(X)
    lv = sorted(p for v in (x - 1, x + 1) for p in factorint(v) if p > L)
    par = {p: None for p in lv}
    order = []
    dq = deque(lv)
    while dq:
        s = dq.popleft()
        order.append(s)
        if twin_above(s, L):
            continue
        for q in arrows(s):
            if q > L and q not in par:
                par[q] = s
                dq.append(q)
    return L, x, lv, par, order


def path(par, s):
    p = [s]
    while par[p[-1]] is not None:
        p.append(par[p[-1]])
    return p[::-1]


def chain(pth):
    ks = [kcol(star(p)) for p in pth]
    cof = []
    for a, b in zip(pth, pth[1:]):
        m = 2 - star(a)
        assert m % star(b) == 0
        cof.append(m // star(b))
    return ks, cof


exc1c = 0
exc2a = 0
splits = 0
multi_checked = 0
F2 = {}
F3 = {}
lowup = [0, 0]
F4 = {}
climb = 0
ends = []  # (kind, d, key, base, path, cofactor word)
for n in twins:
    L, x, lv, par, order = tree(n)
    # 1c on every split of a non-twin row of the tree
    for r in order:
        if twin_above(r, L):
            continue
        kr = kcol(star(r))
        cols = split_cols(2 - star(r))
        acc = 0
        for c in cols:
            acc = cplus(acc, c)
        assert acc == -kr
        splits += 1
        if len([q for q in arrows(r) if q > L]) >= 2:
            multi_checked += 1
        if min(v3(c) for c in cols) > v3(kr):
            exc1c += 1
        for i in range(1, min(v3(kr), 12) + 1):
            if sum(1 for c in cols if c % 3 ** i) == 1:
                exc1c += 1
    tw = [s for s in order if twin_above(s, L)]
    if tw:
        climb += 1
        e = tw[0]
        pth = path(par, e)
        d = len(pth) - 1
        F2[d] = F2.get(d, 0) + 1
        ke = kcol(star(e))
        F3[v3(ke)] = F3.get(v3(ke), 0) + 1
        lowup[0 if e % 6 == 5 else 1] += 1
        ks, cof = chain(pth)
        prof = tuple(v3(k) for k in ks)
        F4[prof] = F4.get(prof, 0) + 1
    # every branch end: twin ends above L and stuck rows, with their BFS paths
    for s in order:
        kind = "twin" if twin_above(s, L) else ("stuck" if stuck(s, L) else None)
        if kind is None:
            continue
        pth = path(par, s)
        ks, cof = chain(pth)
        for i in range(1, len(pth)):
            kp, kq, kss = ks[i - 1], ks[i], kcol(cof[i - 1])
            if v3(kq) != v3(kp + kss) and not (kq == 0 and kp + kss == 0):
                exc2a += 1
        d = len(pth) - 1
        if d == 0:
            key = (None, None, v3(ks[0]), star(s) % 9)
        else:
            key = (v3(ks[-2]), v3(kcol(cof[-1])), v3(ks[-1]), star(s) % 9)
        ends.append((kind, d, key, n, pth, tuple(cof)))
say(f"1c: splits of non-twin tree rows {splits} (with two or more H-arrows: {multi_checked}): exceptions {exc1c}")
say(f"2a: v3(k_q) = v3(k_r + k_s) on every step of every branch to an end: exceptions {exc2a}")
say(f"F1: bases {len(twins)}, climbing at level 1 {climb}, failing {len(twins) - climb}")
say(f"F2: length of the first-found escaping branch {dict(sorted(F2.items()))}")
say(f"F3: v3 of the twin end's column {dict(sorted(F3.items()))}; lower {lowup[0]}, upper {lowup[1]}")
say(f"F4: v3 profiles (most common) {sorted(F4.items(), key=lambda t: -t[1])[:8]}")

# 1c instance at column 52
for n in (52,):
    L, x, lv, par, order = tree(n)
    r = 169667
    kr = kcol(star(r))
    cols = split_cols(2 - star(r))
    say(f"1c instance: column 52, row 169667 at column {kr} (v3 {v3(kr)}); turned column {-kr} splits into "
        f"{[(q, kcol(star(q)), v3(kcol(star(q)))) for q, e in factorint(abs(2 - star(r))).items()]}")

# ---- 2b: separation keys
keys = {}
for kind, d, key, n, pth, cof in ends:
    keys.setdefault((d > 0, key), {"twin": [], "stuck": []})[kind].append((n, pth, cof))
both = [(k, v) for k, v in keys.items() if v["twin"] and v["stuck"]]
single = [(k, v) for k, v in keys.items() if len(v["twin"]) + len(v["stuck"]) >= 2 and not (v["twin"] and v["stuck"])]
say(f"2b: ends: twin {sum(1 for e in ends if e[0] == 'twin')}, stuck {sum(1 for e in ends if e[0] == 'stuck')}; "
    f"keys (depth > 0, (v3 parent, v3 cofactor, v3 end, class mod 9)): {len(keys)}; keys holding both kinds {len(both)}; "
    f"keys with >= 2 ends of one kind only {len(single)}")
both.sort(key=lambda kv: -(len(kv[1]['twin']) + len(kv[1]['stuck'])))
for k, v in both[:4]:
    t, s = v["twin"][0], v["stuck"][0]
    say(f"   key {k}: twin {len(v['twin'])}, stuck {len(v['stuck'])}; instance twin end: column {t[0]} path {t[1]} "
        f"cofactors {t[2]}; stuck end: column {s[0]} path {s[1]} cofactors {s[2]}")
say(f"   one-kind keys with >= 2 ends: {[(k, len(v['twin']), len(v['stuck'])) for k, v in single][:12]}")

# ---- 2c: cofactor words
words = {}
for kind, d, key, n, pth, cof in ends:
    words.setdefault(cof, {"twin": [], "stuck": []})[kind].append((n, pth))
mixed = [(w, v) for w, v in words.items() if v["twin"] and v["stuck"]]
mixed.sort(key=lambda wv: (len(wv[0]), -(len(wv[1]['twin']) + len(wv[1]['stuck']))))
say(f"2c: distinct cofactor words {len(words)}; words with both end kinds {len(mixed)}")
for w, v in mixed[:4]:
    say(f"   word {w}: twin {len(v['twin'])} (first {v['twin'][0]}), stuck {len(v['stuck'])} (first {v['stuck'][0]})")
# same word, same start class: the end column is an affine map of the start column
for w, v in mixed[:2]:
    t, s = v["twin"][0], v["stuck"][0]
    say(f"   word {w}: start columns {kcol(star(t[1][0]))} (twin end) and {kcol(star(s[1][0]))} (stuck end); end columns "
        f"{kcol(star(t[1][-1]))}, {kcol(star(s[1][-1]))}; turned end numbers {2 - star(t[1][-1])} = "
        f"{dict(factorint(abs(2 - star(t[1][-1]))))}, {2 - star(s[1][-1])} = {dict(factorint(abs(2 - star(s[1][-1]))))}")

# mirror pair of the twin ends: n' > n
exc = 0
for kind, d, key, n, pth, cof in ends:
    if kind == "twin":
        e = pth[-1]
        npr = (e + 1) // 6 if e % 6 == 5 else (e - 1) // 6
        if not npr > n:
            exc += 1
say(f"3: every twin end above L lands on a mirror pair (n', -n') with n' > n: exceptions {exc}")
print("\n".join(out), file=open("C:/dev/clean/work/S/session94_out.txt", "w"))
