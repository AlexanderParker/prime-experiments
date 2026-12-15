# Session 156, line S: the forward route at v = 3 (session156.md 2b). With sigma = 1 and beta a root of unity,
# Z = d + (d eps beta^2) xi + conj lies in A_3 iff w = 3d - A d^3 lies in A_2, A = 2 - theta_2 (S-type) or 2 + theta_2
# (T-type) up to Galois. Search d in [-R, R]^9 (c-basis of K_2); the tower test LTW_3.
import os, sys, math, itertools
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1
import session153a as s3
from session156a import Base

OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


def v3(y):
    k = 0
    while y and y % 3 == 0:
        y //= 3; k += 1
    return k


def pair(a, b):
    lo, hi = sorted((abs(a), abs(b)))
    if hi - lo != 2 or (lo + 1) % 6 or not (sp.isprime(lo) and sp.isprime(hi)):
        return '-'
    y = (lo + 1) // 6
    return 'twin, y = %d, level %d' % (y, v3(y))


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    K = Base(2)
    say('# Session 156: the forward route at v = 3, d in [-%d, %d]^9 (session156b.py %d)' % (R, R, R)); say()
    th = np.array([2 * math.cos(2 * math.pi * j / 27) for j in K.js])
    maps = (('F_S, A = 2 - theta_2', [2, -1] + [0] * 7, 2 - th), ('F_T, A = 2 + theta_2', [2, 1] + [0] * 7, 2 + th))
    # LTW_3
    s = K.from_emb([math.sin(2 * math.pi * 9 * j / 27) / math.sin(2 * math.pi * 13 * j / 27) for j in K.js])
    lam = maps[0][1]
    say('## LTW_3: s^(3) = (zeta^9 - zeta^-9)/(zeta^13 - zeta^-13) = %s (c-basis), N = %d; lambda_3 s^2 = %s' % (
        s, K.norm(s), K.mul(lam, K.mul(s, s))))
    for k in (1, 2, 18):
        ks = K.sc(k, s)
        say('- k = %d: E(k s) = e_2 + e_4 + ... = %d (0 iff k s in A_2)' % (k, s3.E_exact(K.Ms, ks)))
    say()
    E = K.E
    pts = (2 * R + 1) ** 9
    say('## The two maps on %d points d' % pts)
    for name, A, Af in maps:
        hits = []
        it = itertools.product(range(-R, R + 1), repeat=9)
        while True:
            chunk = list(itertools.islice(it, 200000))
            if not chunk:
                break
            D = np.array(chunk, dtype=float)
            df = D @ E.T
            wf = 3 * df - Af * df ** 3
            Nm = np.prod(1 - wf, axis=1); Np = np.prod(1 + wf, axis=1)
            ok = (np.abs(Nm) < 1e7) & (np.abs(Np) < 1e7) & (np.abs(Nm + Np - 2) < 1e-6 * (1 + np.abs(Nm) + np.abs(Np)))
            for i in np.where(ok)[0]:
                d = [int(t) for t in chunk[i]]
                w = K.add(K.sc(3, d), K.sc(-1, K.mul(A, K.mul(d, K.mul(d, d)))))
                if s3.E_exact(K.Ms, w) != 0:
                    continue
                a = K.norm(K.add(K.one(), K.sc(-1, w))); b = K.norm(K.add(K.one(), w))
                hits.append((d, w, a, b))
        say('### %s: %d points of A_3 (exact), members below 10^7' % (name, len(hits)))
        say('| d | w = F(d) | N(1 - w), N(1 + w) | factorizations | pair |'); say('|---|---|---|---|---|')
        bypair = {}
        for d, w, a, b in sorted(hits, key=lambda h: (abs(h[2]) + abs(h[3]), h[0])):
            say('| %s | %s | %d, %d | %s ; %s | %s |' % (d, w, a, b, s1.fac(a), s1.fac(b), pair(a, b)))
            key = tuple(sorted((abs(a), abs(b))))
            bypair[key] = bypair.get(key, 0) + 1
        say()
        say('By pair: ' + '; '.join('%d, %d: %d (%s)' % (k[0], k[1], c, pair(*k)) for k, c in sorted(bypair.items())))
        say()
    with open(os.path.join(HERE, 'session156b_fwd%d.txt' % R), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
