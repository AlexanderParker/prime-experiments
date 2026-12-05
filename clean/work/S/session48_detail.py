"""Session 48, detail of test T: the chains behind the tight combs, and two slices of the table."""
import math

import numpy as np


def u(p):
    return pow(6, -1, p)


def gaps_of(rows):
    P = math.prod(rows)
    struck = np.zeros(P, dtype=bool)
    for p in rows:
        struck[u(p)::p] = True
        struck[p - u(p)::p] = True
    o = np.flatnonzero(~struck).astype(np.int64)
    return P, o, np.diff(o, append=o[0] + P)


def best_chain(o, d, P, n, a):
    """The longest chain of class a (two classes at distance a mod n): its gaps, start o_0 and count."""
    N = len(d)
    pre = np.concatenate(([0], np.cumsum(d)))
    e = d % n
    nz = np.flatnonzero(e)
    K = len(nz)
    f = e[nz]
    pos = lambda j: nz[j % K] + N * (j // K)
    pe = lambda x: pre[x % N] + P * (x // N)
    br = np.flatnonzero((f + np.roll(f, -1)) % n != 0)
    start = (br + 1) % K
    L = (np.roll(br, -1) - start) % K + 1
    A, B = pos(br), pos(br + L + 1)
    tot = pe(B + 1) - pe(A)
    sel = np.flatnonzero(np.minimum(f[start], n - f[start]) == a)
    if len(sel) == 0:
        return None
    best = int(tot[sel].max())
    w = sel[tot[sel] == best]
    i = int(w[0])
    idx = np.arange(int(A[i]), int(B[i]) + 1) % N
    return best, len(w), int(o[int(A[i]) % N]), [int(x) for x in d[idx]]


def E_all(d, P, n):
    N = len(d)
    pre = np.concatenate(([0], np.cumsum(d)))
    e = d % n
    nz = np.flatnonzero(e)
    K = len(nz)
    f = e[nz]
    pos = lambda j: nz[j % K] + N * (j // K)
    pe = lambda x: pre[x % N] + P * (x // N)
    k = np.arange(K)
    E0 = int((pe(pos(k + 1) + 1) - pe(pos(k))).max())
    G = np.zeros(n // 2 + 1, dtype=np.int64)
    br = np.flatnonzero((f + np.roll(f, -1)) % n != 0)
    start = (br + 1) % K
    L = (np.roll(br, -1) - start) % K + 1
    tot = pe(pos(br + L + 1) + 1) - pe(pos(br))
    np.maximum.at(G, np.minimum(f[start], n - f[start]), tot)
    return E0, [max(E0, int(G[a])) for a in range(1, n // 2 + 1)]


PR = [5, 7, 11, 13, 17, 19, 23]
data = {q: gaps_of([p for p in PR if p <= q]) for q in (11, 19, 23)}
for q, n, a in ((23, 27, 4), (23, 29, 4), (23, 29, 10), (23, 25, 2), (19, 23, 2), (19, 23, 8), (23, 23, None),
                (11, 11, None), (23, 20, None)):
    P, o, d = data[q]
    F = int(d.max())
    E0, Es = E_all(d, P, n)
    for aa in ([a] if a else [x + 1 for x, E in enumerate(Es) if E > F + n]):
        r = best_chain(o, d, P, n, aa)
        if r is None:
            print(f"q = {q}, comb (a = {aa}, n = {n}): no chain of two classes; E0 = {E0}")
            continue
        best, cnt, o0, g = r
        print(f"q = {q}, comb (a = {aa}, n = {n}): E = {max(best, E0)} (two-class chain {best}, one-class E0 = {E0}), "
              f"F + n = {F + n}; {cnt} chains at the maximum; first at o_0 = {o0}: gaps {g}, kills {len(g) - 1}, "
              f"inner gaps mod n {[x % n for x in g[1:-1]]}, first to last kill {sum(g[1:-1])}, ends {g[0] + g[-1]}")
for q, n in ((19, 23), (23, 29)):
    P, o, d = data[q]
    E0, Es = E_all(d, P, n)
    print(f"q = {q}, lap {n}: one-class E0 = {E0}; E by tooth distance a = 1..{n // 2}: {Es}")
