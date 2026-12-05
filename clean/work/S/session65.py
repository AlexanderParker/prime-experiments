"""Session 65, line S: how a class of the row 5 dies (run from work/S).

Parts:
  SIEVE q      the longest run of struck columns of the machine 5..q over its whole period, from the open columns
               built residue by residue (Chinese remainder theorem), sorted, largest cyclic gap minus one
  DEATH q [a]  per class of the row 5: the chain to the death column c* (mu = 1); the alive tuples at c*, their
               pins, the moves onto the phases on c*, the distances; and at every column the union bound
               1 - mu <= (1 - mu^U) + beta (beta = share of the alive tuples with a row on a linking phase)
Two teeth: the free row p at the phase u strikes n iff n = u or n = u + h_p mod p (h_p = 3^-1 mod p).
The column n of the machine (phase 0) is struck iff some row p divides (6n - 1)(6n + 1).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
PR = [5, 7, 11, 13, 17, 19, 23, 29]
L2 = {19: 51, 23: 70, 29: 91}


def part_sieve(q):
    rows = [p for p in PR if p <= q]
    R = np.array([0], dtype=np.int64)
    M = 1
    for p in rows:
        i6 = pow(6, -1, p)
        bad = {i6 % p, (-i6) % p}
        n = (R[:, None] + M * np.arange(p, dtype=np.int64)[None, :]).ravel()
        r = n % p
        keep = (r != min(bad)) & (r != max(bad))
        R = n[keep]
        M *= p
        del n, r, keep
    R.sort()
    gaps = np.diff(R)
    wrap = M - R[-1] + R[0]
    g = max(int(gaps.max()), int(wrap))
    out = {"q": q, "period": M, "open_columns": int(R.size), "open_expected": math.prod(p - 2 for p in rows),
           "largest_gap": g, "longest_struck_run": g - 1, "sec": round(time.time() - T0, 1)}
    print(out, flush=True)
    fn = os.path.join(HERE, "s65_sieve.json")
    allr = json.load(open(fn)) if os.path.exists(fn) else {}
    allr[str(q)] = out
    json.dump(allr, open(fn, "w"), indent=1)


def fixed_cols(a, Lmax):
    return [n for n in range(1, Lmax + 1) if (n + a) % 5 not in (1, 4)]


def strikes(p, h, u, x):
    return (x - u) % p in (0, h)


def part_death(q, classes):
    F = [p for p in PR if 7 <= p <= q]
    H = {p: pow(3, -1, p) for p in F}
    nt = math.prod(F)
    strides = [math.prod(F[j + 1:]) for j in range(len(F))]
    ids = np.arange(nt, dtype=np.int64)
    U0 = np.stack([((ids // strides[j]) % p).astype(np.int8) for j, p in enumerate(F)], axis=1)
    del ids
    res = {"q": q, "free": F, "h": H, "classes": []}
    for a in classes:
        cols = fixed_cols(a, L2[q])
        u = U0
        T = {p: np.zeros(p, dtype=bool) for p in F}
        Sres = {p: set() for p in F}
        colrecs = []
        death = None
        for k, c in enumerate(cols):
            lev = np.ones(u.shape[0])
            openc = np.ones(u.shape[0], dtype=bool)
            onJ = np.zeros(u.shape[0], dtype=bool)
            linked = False
            for j, p in enumerate(F):
                r = c % p
                ph = [r, (r - H[p]) % p]
                Jp = [v for v in ph if T[p][v]]
                if Jp:
                    linked = True
                    for v in Jp:
                        onJ |= u[:, j] == v
                old = r in Sres[p]
                m = int(T[p].sum())
                if old:
                    lv = np.full(p, 1 - 2 / p)
                else:
                    lv = np.where(T[p], 1.0, max(0.0, 1 - 2 / (p - m)) if p - m > 0 else 0.0)
                lev *= lv[u[:, j]]
                openc &= (u[:, j] != ph[0]) & (u[:, j] != ph[1])
            mu, muU, beta = float(openc.mean()), float(lev.mean()), float(onJ.mean())
            colrecs.append({"c": c, "alive": int(u.shape[0]), "mu": mu, "muU": muU, "beta": beta,
                            "linked": linked, "U1_slack": (1 - muU) + beta - (1 - mu)})
            if openc.all():
                death = (k, c)
                break
            u = u[~openc]
            for p in F:
                r = c % p
                T[p][r] = True
                T[p][(r - H[p]) % p] = True
                Sres[p].add(r)
        k, cs = death
        E = cols[:k]
        tuples = []
        for t in u.tolist():
            rows = []
            for j, p in enumerate(F):
                h = H[p]
                st = [x for x in E if strikes(p, h, t[j], x)]
                others = [i for i in range(len(F)) if i != j]
                pins = [x for x in st if not any(strikes(F[i], H[F[i]], t[i], x) for i in others)]
                r = cs % p
                moves = []
                for v in (r, (r - h) % p):
                    lost = [x for x in E if not strikes(p, h, v, x)
                            and not any(strikes(F[i], H[F[i]], t[i], x) for i in others)]
                    moves.append({"phase": v, "lost": lost,
                                  "lost_are_pins_missed": all(x in pins and not strikes(p, h, v, x) for x in lost)})
                dist = [(cs - x) % p for x in pins]
                kind = ["0" if d == 0 else ("h" if d == h else ("p-h" if d == p - h else "non")) for d in dist]
                last = max(st) if st else None
                rows.append({"p": p, "phase": t[j], "strikes_E": st, "pins": pins, "pin_dist": dist,
                             "pin_kind": kind, "moves": moves,
                             "last": last, "window_since_last": (cs - last) if last else None,
                             "fixed_since_last": sum(1 for x in E if last is not None and x > last)})
            tuples.append({"phases": t, "rows": rows,
                           "strikes_cstar": [F[j] for j in range(len(F)) if strikes(F[j], H[F[j]], t[j], cs)]})
        res["classes"].append({"a": a, "cstar": cs, "E": E, "cols": colrecs, "tuples": tuples})
        print("class", a, "c*", cs, "alive", len(tuples), round(time.time() - T0, 1), flush=True)
    tag = "".join(map(str, classes))
    json.dump(res, open(os.path.join(HERE, f"s65_death_{q}_{tag}.json"), "w"))


if __name__ == "__main__":
    if sys.argv[1] == "SIEVE":
        part_sieve(int(sys.argv[2]))
    elif sys.argv[1] == "DEATH":
        part_death(int(sys.argv[2]), [int(x) for x in sys.argv[3]] if len(sys.argv) > 3 else list(range(5)))
