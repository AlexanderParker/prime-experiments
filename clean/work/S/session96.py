"""Session 96 checks: the word constant E, the alignment congruence on every walk prefix, the size law, the
exception E (1 - 6t) = 2, a congruence instance with a nonempty word and t != 0, the one-leg landing readings."""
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


from math import isqrt


def wE(word):
    E = 2
    for k in reversed(word):
        E = 2 - (1 - 6 * k) * E
    return E


twins = [n for n in range(1, 3001) if isprime(6 * n - 1) and isprime(6 * n + 1)]

# every walk prefix in both legs (each simple walk to a twin end, and every prefix of it, as a walk to its last row)
exc1a = exc1b = exc_e6 = letter0 = 0
nprefix = 0
aligned_pref = []
size_exc = 0
seen_pref = set()
land = {"0": 0, "d": 0}
land_exc = 0
nonland = nonland_prime_q = 0
fixed_forced = {"y": 0, "class": 0, "v3": 0, "above": 0}
E2 = 0
band_ok = 0
for n in twins:
    L, x, rN, rNp = legs(n)
    N, Np = x - 1, x + 1
    if isqrt(7 * N) > L:
        band_ok += 1
    for leg, starts in (("N", rN), ("N'", rNp)):
        ws, hc = all_walks(starts, L)
        assert not hc
        for pth in ws:
            for j in range(1, len(pth) + 1):
                pre = tuple(pth[:j])
                if (n, leg, pre) in seen_pref:
                    continue
                seen_pref.add((n, leg, pre))
                nprefix += 1
                ks, word = walk_of(list(pre))
                if 0 in word:
                    letter0 += 1
                S, g, C = word_consts(word)
                E = wE(word)
                if E != 1 + g * S + 6 * g * C:
                    exc1a += 1
                if (E - 1 - g) % 6:
                    exc_e6 += 1
                if E == 2:
                    E2 += 1
                xs, y = ks[0], ks[-1]
                ps = 1 - 6 * xs
                q = 1 + 6 * y
                if ps != E - g * S * q:
                    exc1a += 1
                # cofactor column of the start row in its level number
                num = -N if leg == "N" else Np
                c = num // ps
                assert num == ps * c
                t = kcol(c)
                if leg == "N":
                    lhs = Np % q == 0
                    rhs = (2 - E * (1 - 6 * t)) % q == 0
                    other = Np
                else:
                    lhs = N % q == 0
                    rhs = (E * (1 - 6 * t) - 2) % q == 0
                    other = N
                if lhs != rhs:
                    exc1b += 1
                if lhs:
                    aligned_pref.append((n, leg, pre, word, t, q, E))
                    if abs(q) > 7 and E * (1 - 6 * t) != 2:
                        if (abs(q) - 2) * (abs(q) - 7) > 7 * N:
                            size_exc += 1
                # one-leg reading
                end = pre[-1]
                is_land = twin_above(end, L)
                # fixed quantities: y from the end map, class of p* mod q, v3 chain, |y| > n
                if S * y == g * xs + C:
                    fixed_forced["y"] += 1
                if (ps - E) % q == 0:
                    fixed_forced["class"] += 1
                ok = True
                for i in range(1, len(ks)):
                    if v3(ks[i]) != v3(ks[i - 1] + word[i - 1]) and not (ks[i] == 0 and ks[i - 1] + word[i - 1] == 0):
                        ok = False
                fixed_forced["v3"] += ok
                if abs(y) > n:
                    fixed_forced["above"] += 1
                if is_land:
                    land["0" if j == 1 else "d"] += 1
                    if not isprime(abs(q)):
                        land_exc += 1
                else:
                    nonland += 1
                    if isprime(abs(q)):
                        nonland_prime_q += 1
say(f"walk prefixes (distinct, per leg): {nprefix}; bases with sqrt(7N) > L: {band_ok} of {len(twins)}")
say(f"1a: E = 1 + gS + 6gC and p* = E - g S q: exceptions {exc1a}; E = 1 + g mod 6: exceptions {exc_e6}; "
    f"prefixes with E = 2: {E2}; words with the letter 0 (cofactor 1): {letter0}")
say(f"1b: q | other level number iff the congruence: exceptions {exc1b}; aligned prefixes {len(aligned_pref)}")
for a in aligned_pref[:3]:
    say(f"   aligned prefix: base {a[0]} leg {a[1]} walk {list(a[2])} word {a[3]} t {a[4]} q {a[5]} E {a[6]}")
say(f"   aligned prefixes with t != 0: {sum(1 for a in aligned_pref if a[4] != 0)}; with a nonempty word: "
    f"{sum(1 for a in aligned_pref if a[3])}")
say(f"2a: size law (|q| - 2)(|q| - 7) <= 7N on aligned prefixes with |q| > 7 and E c != 2: exceptions {size_exc}")
say(f"3: landings depth 0 {land['0']}, depth >= 1 {land['d']}; landings with q not prime {land_exc}; non-landing "
    f"walk ends {nonland}, of them with q prime {nonland_prime_q}")
say(f"3: fixed by start column and word, on all {nprefix} prefixes: y from the end map {fixed_forced['y']}, class "
    f"p* = E mod q {fixed_forced['class']}, v3 chain {fixed_forced['v3']}, |y| > n {fixed_forced['above']}")

# ---- 1d: the word [k, 0] has E = 2
say(f"1d: E([k, 0]) for k = -3..3: {[wE([k, 0]) for k in range(-3, 4)]}; S([k, 0]) {[word_consts([k, 0])[0] for k in range(-3, 4)]}")

# ---- 2: a congruence instance with a nonempty word and t != 0, built by solving for t
def instance(A, y, s):
    """Twin pair with lower member A at column y (q = 1 + 6y the upper member), one step p -> A with cofactor s."""
    q = 1 + 6 * y
    ps = 2 - s * (-A)
    word = [kcol(s)]
    S, g, C = word_consts(word)
    E = wE(word)
    assert ps == E - g * S * q
    t0 = ((E - 2) * pow(6 * E, -1, q)) % q
    M = -ps * (1 - 6 * t0)
    say(f"2 instance: twin pair ({A}, {q}) at columns ({y}, {-y}), word {word} (s = {s}), p* = {ps} "
        f"(prime {isprime(abs(ps))}, class mod 9: {ps % 9}), q class mod 9: {q % 9}, E = {E}; t = {t0} mod {q}; "
        f"M = -p*(1 - 6t) = {M}, M + 2 = {q} * {(M + 2) // q}")
    cl_p = [r for r in range(abs(ps)) if (T(6 * r) - 1) % abs(ps) == 0]
    cl_q = [r for r in range(q) if (T(6 * r) + 1) % q == 0]
    reps = sorted(r for r in range(abs(ps) * q) if r % abs(ps) in cl_p and r % q in cl_q) if cl_p and cl_q else []
    say(f"   level constraint: n with |p| | T(6n) - 1: classes mod {abs(ps)} {cl_p}; n with q | T(6n) + 1: classes "
        f"mod {q} {cl_q}; classes of n mod {abs(ps) * q}: {reps}; q above L needs n <= {(A + 1) // 6}; "
        f"meeting: {[r for r in reps if r <= (A + 1) // 6]}")
    return reps


instance(101, 17, 7)
# a twin pair and a step with both rows in the level class +-1 mod 9: q = 6y + 1 = 1 mod 9, s = 1 mod 18
A, y = 107, 18
for s in list(range(19, 2000, 18)) + list(range(-17, -2000, -18)):
    ps = 2 + A * s
    if isprime(abs(ps)) and ps % 9 in (1, 8):
        reps = instance(A, y, s)
        break
print("\n".join(out), file=open("C:/dev/clean/work/S/session96_out.txt", "w"))
